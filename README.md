# LogisticaAI

Aplicación de asistente de planificación logística construida con Python, Streamlit, LangGraph y RAG local. El sistema permite cargar archivos tabulares (CSV/XLSX) y combinar análisis cuantitativo sobre los datos con información documental de negocio indexada en FAISS.

## Qué hace este proyecto

La app funciona como un agente conversacional orientado a operaciones logísticas. A partir de una consulta del usuario, el flujo:

- clasifica la intención de la consulta,
- valida si el archivo cargado tiene las columnas necesarias,
- ejecuta análisis dinámicos sobre el DataFrame con Python/Pandas,
- recupera contexto del negocio desde documentos PDF indexados,
- genera un reporte final en Markdown con hallazgos y recomendaciones.

## Funcionalidades principales

- Interfaz web con Streamlit.
- Análisis de archivos CSV/XLSX cargados por el usuario.
- Ejecución de código Python/Pandas generado automáticamente por el LLM.
- Soporte para gráficos generados durante el análisis.
- Recuperación de contexto con RAG sobre documentos PDF.
- Flujo de trabajo con LangGraph para orquestar triaje, análisis y redacción final.
- Configuración centralizada de paths y modelo de embeddings.

## Arquitectura

El sistema sigue una arquitectura en capas orientada a un agente conversacional:

```text
Usuario / Streamlit
        │
        ▼
   app.py (UI + orquestación)
        │
        ├─> Estado compartido (estado.py)
        │
        ├─> LangGraph
        │      ├─ triage
        │      ├─ analista_datos
        │      ├─ recuperador_rag
        │      └─ especialista_logistico
        │
        ├─> herramientas.py
        │      ├─ retriever FAISS
        │      └─ ejecución de código Pandas/Python
        │
        └─> indexador.py
               └─ PDFs -> chunks -> FAISS
```

### Componentes principales

- Capa de interfaz: Streamlit expone la carga de archivos, la consulta del usuario y la visualización del reporte.
- Capa de orquestación: LangGraph coordina los nodos del agente y decide si avanzar al análisis o solicitar información adicional.
- Capa de análisis: el analista ejecuta consultas dinámicas sobre el DataFrame usando Pandas y Python.
- Capa de conocimiento: los documentos PDF se transforman en embeddings y se almacenan en FAISS para recuperación semántica.
- Capa de respuesta: el especialista integra los hallazgos cuantitativos con el contexto documental para producir un informe final.

## Estructura del repositorio

```text
Proyecto/
├── app.py                 # UI de Streamlit y orquestación del flujo
├── config.py              # Rutas base, modelo de embeddings y configuración
├── estado.py              # Estado compartido del grafo de LangGraph
├── herramientas.py        # Retriever RAG y herramienta de análisis con Pandas
├── indexador.py           # Indexa PDFs en FAISS para usar como base de conocimiento
├── prompts.py             # Prompts del triaje, analista y especialista
├── requirements.txt       # Dependencias del proyecto
├── data/estructura/       # PDFs con información documental del negocio
├── vectorstore/           # Índice FAISS generado por indexador.py
├── tests/                 # Pruebas de configuración y rutas
└── temp_charts/           # Gráficos generados en tiempo de ejecución (si existen)
```

## Requisitos

- Python 3.10 o superior.
- Acceso a una API de Groq para el modelo LLM.
- Acceso a Google AI para embeddings y RAG (si se quiere indexar y recuperar documentos con Google Generative AI).

## Instalación

1. Crear y activar un entorno virtual:

```bash
python -m venv venv
venv\Scripts\activate
```

2. Instalar dependencias:

```bash
pip install -r requirements.txt
```

3. Crear un archivo `.env` en la raíz del proyecto con las variables necesarias:

```env
GROQ_API_KEY=tu_clave_de_groq
GOOGLE_API_KEY=tu_clave_de_google
GROQ_MODEL=llama-3.3-70b-versatile
```

> Si no se define `GOOGLE_API_KEY`, la parte de RAG puede quedar desactivada o limitada según la disponibilidad del entorno.

## Uso

### 1) Preparar la base de conocimiento (opcional pero recomendado)

Colocá uno o más archivos PDF en la carpeta `data/estructura/` y ejecutá:

```bash
python indexador.py
```

Esto genera o actualiza el índice FAISS en `vectorstore/db_logistica`.

### 2) Iniciar la aplicación

```bash
streamlit run app.py
```

### 3) Usar la app

- Subí un archivo CSV o Excel.
- Escribí una consulta en lenguaje natural.
- Presioná "Analizar".

La aplicación intentará responder con:

- un análisis cuantitativo sobre los datos del archivo,
- contexto de negocio recuperado desde los PDFs,
- un reporte final consolidado.

## Flujo del agente

El grafo de LangGraph sigue este camino:

```text
triage -> pedir_info (si faltan columnas críticas) -> END
   \-> analista_datos -> recuperador_rag -> especialista_logistico -> END
```

### Nodos principales

- `triage`: clasifica la consulta y detecta si faltan columnas técnicas clave.
- `pedir_info`: solicita aclaraciones si la información disponible es insuficiente.
- `analista_datos`: ejecuta análisis sobre el DataFrame con Pandas y Python.
- `recuperador_rag`: recupera contexto documental desde FAISS.
- `especialista_logistico`: compone el reporte final y resume las conclusiones.

## Notas importantes

- El análisis de datos se basa en el contenido del archivo cargado en la sesión de Streamlit.
- El LLM puede generar código Python para ejecutar operaciones sobre el DataFrame; conviene revisar el resultado cuando el archivo contiene datos sensibles.
- Los gráficos que se generan durante el análisis se guardan en `temp_charts/`.
- Los documentos PDF se fragmentan y se indexan para permitir búsquedas semánticas relevantes al problema planteado.

## Pruebas

El proyecto incluye pruebas básicas de configuración en la carpeta `tests/`.

Para ejecutarlas:

```bash
pytest -q
```

## Estado del proyecto

Este repositorio ya incorpora una versión funcional del flujo de agente, con interfaz web, RAG documental y análisis de datos sobre archivos tabulares. La documentación se ha actualizado para reflejar el diseño actual y los pasos de ejecución reales del proyecto.

## Capturas del deploy

![alt text](image-2.png)

![alt text](image-3.png)

![alt text](image-4.png)

## Direccion de la app realizado el deploy en Stremlit

https://gcpxiatgpmuz7sgxk5ghev.streamlit.app/