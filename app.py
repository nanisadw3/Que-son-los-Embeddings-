import os
import numpy as np
from flask import Flask, jsonify, request, render_template
from qdrant_client import QdrantClient
from qdrant_client.http import models
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA

app = Flask(__name__)

# Initialize Qdrant Client (running locally on port 6333 in docker)
# We will use localhost because the app is running on the host machine.
QDRANT_HOST = os.environ.get("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.environ.get("QDRANT_PORT", 6333))
qdrant_client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

# Initialize local sentence-transformers model (downloads on first run, ~220MB, multilingual supporting Spanish)
print("Loading sentence-transformers model (paraphrase-multilingual-MiniLM-L12-v2)...")
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
print("Model loaded successfully!")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/health", methods=["GET"])
def health():
    try:
        # Check connection to Qdrant
        qdrant_client.get_collections()
        return jsonify({"status": "ok", "qdrant_connected": True})
    except Exception as e:
        return jsonify({"status": "error", "qdrant_connected": False, "error": str(e)})

@app.route("/api/collections", methods=["GET"])
def get_collections():
    try:
        collections_response = qdrant_client.get_collections()
        collections = [c.name for c in collections_response.collections]
        return jsonify({"collections": collections})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/collections", methods=["POST"])
def create_collection():
    data = request.json or {}
    name = data.get("name")
    if not name:
        return jsonify({"error": "Collection name is required"}), 400
    
    try:
        # MiniLM-L6-v2 produces 384-dimensional embeddings
        qdrant_client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(
                size=384,
                distance=models.Distance.COSINE
            )
        )
        return jsonify({"message": f"Collection '{name}' created successfully."})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/collections/<name>", methods=["DELETE"])
def delete_collection(name):
    try:
        qdrant_client.delete_collection(collection_name=name)
        return jsonify({"message": f"Collection '{name}' deleted successfully."})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/embed", methods=["POST"])
def get_embedding():
    data = request.json or {}
    text = data.get("text")
    if not text:
        return jsonify({"error": "Text is required"}), 400
    
    try:
        embedding = model.encode(text).tolist()
        return jsonify({
            "text": text,
            "dimensions": len(embedding),
            "embedding": embedding[:20],  # Return snippet of first 20 dimensions for preview
            "full_embedding": embedding
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/insert", methods=["POST"])
def insert_document():
    data = request.json or {}
    collection_name = data.get("collection_name")
    text = data.get("text")
    metadata = data.get("metadata", {})

    if not collection_name or not text:
        return jsonify({"error": "collection_name and text are required"}), 400

    try:
        # Generate embedding
        embedding = model.encode(text).tolist()
        
        # Get count of points to generate an ID or use UUID/Random
        import uuid
        point_id = str(uuid.uuid4())

        qdrant_client.upsert(
            collection_name=collection_name,
            points=[
                models.PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload={"text": text, **metadata}
                )
            ]
        )
        return jsonify({
            "id": point_id,
            "message": "Document inserted successfully",
            "dimensions": len(embedding)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/documents/<collection_name>", methods=["GET"])
def get_documents(collection_name):
    try:
        # Scroll points to get documents
        response = qdrant_client.scroll(
            collection_name=collection_name,
            limit=100,
            with_payload=True,
            with_vectors=True
        )
        points = response[0]
        documents = []
        for p in points:
            documents.append({
                "id": p.id,
                "text": p.payload.get("text", ""),
                "payload": p.payload,
                "vector_preview": p.vector[:10] if p.vector else []
            })
        return jsonify({"documents": documents})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/search", methods=["POST"])
def search():
    data = request.json or {}
    collection_name = data.get("collection_name")
    query_text = data.get("query_text")
    limit = int(data.get("limit", 5))

    if not collection_name or not query_text:
        return jsonify({"error": "collection_name and query_text are required"}), 400

    try:
        # 1. Generate query embedding
        query_vector = model.encode(query_text).tolist()

        # 2. Search in Qdrant
        response = qdrant_client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=limit,
            with_payload=True,
            with_vectors=True
        )
        search_result = response.points

        # 3. Retrieve all points to generate a visual scatter plot comparison (dimensionality reduction)
        scroll_result = qdrant_client.scroll(
            collection_name=collection_name,
            limit=100,
            with_vectors=True,
            with_payload=True
        )
        stored_points = scroll_result[0]

        # Structure search hits
        hits = []
        for hit in search_result:
            hits.append({
                "id": hit.id,
                "score": hit.score,
                "text": hit.payload.get("text", ""),
                "payload": hit.payload
            })

        # Calculate PCA projections
        # We need all vectors: stored points + query vector
        all_vectors = []
        labels = []
        ids = []

        for p in stored_points:
            if p.vector:
                all_vectors.append(p.vector)
                labels.append(p.payload.get("text", "")[:30] + "...")
                ids.append(p.id)

        # Add the query vector to the set
        all_vectors.append(query_vector)
        labels.append(f"QUERY: '{query_text[:20]}...'")
        ids.append("query")

        # Run PCA to project to 3D and 2D
        projections_3d = []
        projections_2d = []
        
        num_vectors = len(all_vectors)
        if num_vectors >= 3:
            # We have enough vectors to do PCA
            pca_3d = PCA(n_components=3)
            pca_2d = PCA(n_components=2)
            
            coords_3d = pca_3d.fit_transform(all_vectors).tolist()
            coords_2d = pca_2d.fit_transform(all_vectors).tolist()
            
            for i in range(num_vectors):
                projections_3d.append({
                    "id": ids[i],
                    "label": labels[i],
                    "x": coords_3d[i][0],
                    "y": coords_3d[i][1],
                    "z": coords_3d[i][2],
                    "is_query": ids[i] == "query"
                })
                projections_2d.append({
                    "id": ids[i],
                    "label": labels[i],
                    "x": coords_2d[i][0],
                    "y": coords_2d[i][1],
                    "is_query": ids[i] == "query"
                })
        else:
            # If we don't have enough points, generate simple pseudo-coordinates based on vector statistics
            for i, vec in enumerate(all_vectors):
                # Just take mean, std, sum as simple visual 3D coordinates
                x = float(np.mean(vec) * 10)
                y = float(np.std(vec) * 10)
                z = float(np.sum(vec[:10]) * 2)
                projections_3d.append({
                    "id": ids[i],
                    "label": labels[i],
                    "x": x,
                    "y": y,
                    "z": z,
                    "is_query": ids[i] == "query"
                })
                projections_2d.append({
                    "id": ids[i],
                    "label": labels[i],
                    "x": x,
                    "y": y,
                    "is_query": ids[i] == "query"
                })

        return jsonify({
            "query_text": query_text,
            "query_vector_preview": query_vector[:10],
            "hits": hits,
            "projections_3d": projections_3d,
            "projections_2d": projections_2d
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
