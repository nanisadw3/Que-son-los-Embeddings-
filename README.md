# Explorador Didáctico de Embeddings y Bases de Datos Vectoriales (Qdrant)

Este es un proyecto educativo diseñado para entender, visualizar e interactuar con **Embeddings** y **Bases de Datos Vectoriales** utilizando **Flask** (backend), **Qdrant** (base de datos vectorial ejecutada localmente en Docker) y una interfaz gráfica interactiva con visualizaciones en 3D y 2D (usando **Plotly.js**).

---

## 🧠 ¿Qué son los Embeddings?

Un **embedding** (o incrustación) es la representación numérica del "significado" o "concepto" de un fragmento de texto (palabras, frases o documentos completos). 

* **El Proceso:** Un modelo matemático de lenguaje (red neuronal) toma un texto y lo traduce a una **lista de números (vector)**.
* **Geometría Semántica:** La magia reside en que textos con significados similares terminan con vectores muy cercanos en el espacio multidimensional. Por ejemplo, la distancia entre el vector de *"Perro"* y *"Cachorro"* es muy pequeña, mientras que la distancia entre *"Perro"* y *"Microprocesador"* es muy grande.

En este proyecto utilizamos el modelo **`paraphrase-multilingual-MiniLM-L12-v2`** de la biblioteca `sentence-transformers`, el cual genera vectores de **384 dimensiones** y cuenta con soporte nativo para más de 50 idiomas (incluyendo español).

---

## 🗄️ ¿Qué es una Base de Datos Vectorial (Qdrant)?

Las bases de datos tradicionales (SQL/NoSQL) buscan coincidencias exactas de palabras clave. Si buscas *"monarca"*, no encontrarán un documento que diga *"rey"* a menos que contenga la palabra exacta.

Una base de datos vectorial como **Qdrant**:
1. Almacena los vectores (embeddings) junto con sus textos originales.
2. Indexa los vectores para realizar búsquedas espaciales ultrarrápidas.
3. Compara el vector de tu búsqueda contra todos los guardados usando la **Similitud de Coseno** (calculando el ángulo entre vectores en el espacio 384D) para devolverte las coincidencias por **concepto**, incluso si no comparten palabras idénticas.

---

## 🧪 Lecciones Aprendidas durante las pruebas (Casos Reales)

### Caso 1: La trampa de las palabras sueltas frente al contexto
Al guardar la palabra suelta `"corona"` y buscar la adivinanza *"al rey se le pone una..."*, el modelo a veces otorga mayor puntuación a `"un zapato de cuero"` que a `"corona"`. ¿Por qué?
* **Polisemia:** La palabra suelta *"corona"* es ambigua (puede ser la cerveza Corona, el Coronavirus, una corona dental o una corona funeraria). Al no tener contexto, el modelo promedia su significado, diluyendo su cercanía con la realeza.
* **El verbo "poner":** En español, el verbo *"poner"* está fuertemente ligado a vestimenta/calzado (*"ponerse los zapatos"*), por lo que la estructura sintáctica empuja al *"zapato de cuero"* hacia arriba.
* **Solución:** Guardar frases completas con contexto semántico fuerte (ej. *"La corona real de oro que adorna la cabeza del monarca"*). Al realizar una pregunta clara como *"¿Qué objeto ceremonial lleva el monarca sobre su cabeza?"*, la corona gana de forma contundente (61% vs 48% del zapato).

### Caso 2: Importancia de Modelos Multilingües
Los modelos diseñados únicamente para inglés (como `all-MiniLM-L6-v2`) no procesan correctamente la semántica del español. Generan falsos positivos (puntuaciones altas a relaciones gramaticales incorrectas) y no logran agrupar los conceptos adecuadamente. Al migrar a un modelo multilingüe (`paraphrase-multilingual-MiniLM-L12-v2`), las relaciones semánticas en español funcionan con precisión científica.

---

## 🛠️ Tecnologías Utilizadas

* **Backend:** Python 3, Flask.
* **Base de Datos Vectorial:** Qdrant (corriendo localmente en Docker).
* **Embeddings:** SentenceTransformers (`paraphrase-multilingual-MiniLM-L12-v2`).
* **Visualización:** Plotly.js (gráficos interactivos 3D y 2D con proyección PCA).
* **Reducción de Dimensiones:** PCA (Principal Component Analysis) usando Scikit-Learn para proyectar el espacio 384D a 3D/2D visualizable por humanos.

---

## 🚀 Instalación y Uso

### Prerrequisitos

1. Tener **Docker** instalado y corriendo en tu máquina.
2. Iniciar una instancia local de Qdrant:
   ```bash
   docker run -p 6333:6333 -p 6343:6343 -v $(pwd)/qdrant_storage:/qdrant/storage:z qdrant/qdrant
   ```

### Configuración del Proyecto

1. Clona este repositorio:
   ```bash
   git clone https://github.com/nanisadw3/Que-son-los-Embeddings-.git
   cd Que-son-los-Embeddings-
   ```

2. Crea y activa un entorno virtual de Python:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. Instala las dependencias necesarias:
   ```bash
   pip install -r requirements.txt
   ```

4. Ejecuta el servidor de Flask:
   ```bash
   python app.py
   ```

5. Abre en tu navegador:
   👉 **[http://127.0.0.1:5001](http://127.0.0.1:5001)**

---

## 🎮 ¿Cómo interactuar con la aplicación?

1. **Paso 1 (Visualizar Vector):** Escribe una frase y observa cómo se traduce en una lista de números (primeras 20 dimensiones en pantalla).
2. **Paso 2 (Guardar en Qdrant):** Inserta oraciones complejas de temas variados (puedes usar los botones de atajo rápidos).
3. **Paso 3 (Búsqueda Semántica):** Haz preguntas sobre los temas guardados. Observa los porcentajes de similitud semántica y explora el **Mapa Vectorial Espacial 3D** (puedes rotarlo, hacer zoom y ver las etiquetas directamente al lado de los puntos).
