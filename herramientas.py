import io
import os
import sys
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from dotenv import load_dotenv
from langchain_core.tools import Tool
from langchain_experimental.tools import PythonAstREPLTool

from config import EMBEDDING_MODEL, VECTORSTORE_DIR

# Backend no interactivo obligatorio para servidores y entornos GUI como Streamlit
matplotlib.use("Agg")

load_dotenv()

VECTORSTORE_PATH = VECTORSTORE_DIR


# Carga el índice FAISS y devuelve el retriever para RAG (k=6)
def cargar_retriever(k: int = 6):
    try:
        from langchain_community.vectorstores import FAISS
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        if not os.path.isdir(VECTORSTORE_PATH):
            print(f"[herramientas] No se encontró el índice en {VECTORSTORE_PATH}.")
            return None

        if not os.getenv("GOOGLE_API_KEY"):
            print("[herramientas] No se encontró GOOGLE_API_KEY. RAG desactivado.")
            return None

        embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)

        vector_store = FAISS.load_local(
            str(VECTORSTORE_PATH),
            embeddings,
            allow_dangerous_deserialization=True,
        )
        return vector_store.as_retriever(search_kwargs={"k": k})

    except Exception as e:
        print(f"[herramientas] Error al cargar el retriever RAG: {e}")
        return None


# Crea la herramienta de ejecución de código Python/Pandas con soporte para gráficos y salida completa
def crear_herramienta_pandas(df: pd.DataFrame) -> Tool:
    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError("Se requiere un DataFrame de Pandas válido.")

    # Configuración global para evitar que Pandas trunque datos con '...'
    pd.set_option("display.max_rows", None)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)
    pd.set_option("display.max_colwidth", None)

    try:
        repl_base = PythonAstREPLTool(locals={"df": df, "pd": pd, "plt": plt})

        def ejecutar_con_soporte_graficos(codigo: str) -> str:
            # Limpiar estado gráfico previo
            plt.clf()
            plt.close("all")

            # Redirigir la salida estándar para capturar los prints
            stdout_original = sys.stdout
            buffer_stdout = io.StringIO()

            try:
                sys.stdout = buffer_stdout
                resultado_repl = repl_base.run(codigo)
                sys.stdout = stdout_original

                salida_texto = buffer_stdout.getvalue()

                # Si no hubo prints explícitos, usar la salida directa del REPL
                if not salida_texto.strip() and resultado_repl:
                    salida_texto = str(resultado_repl)

                # Verificar si el código ejecutado generó alguna figura en Matplotlib
                if plt.get_fignums():
                    os.makedirs("temp_charts", exist_ok=True)
                    chart_path = "temp_charts/ultimo_grafico.png"
                    plt.savefig(chart_path, bbox_inches="tight", dpi=150)
                    plt.close("all")

                    salida_texto += f"\n\n[GRAFICO_GENERADO: {chart_path}]"

                return (
                    salida_texto.strip()
                    if salida_texto.strip()
                    else "Ejecución completada sin salida explícita."
                )

            except ModuleNotFoundError as e:
                sys.stdout = stdout_original
                plt.close("all")
                if "tabulate" in str(e):
                    return (
                        "Error de dependencia: Falta el paquete 'tabulate' para formatear tablas en Markdown. "
                        "Instálalo en tu entorno con `pip install tabulate`."
                    )
                return f"Error por falta de módulo en el entorno: {str(e)}"

            except Exception as e:
                sys.stdout = stdout_original
                plt.close("all")
                return f"Error en ejecución de código: {str(e)}"

        return Tool(
            name="Analista_Pandas_Python",
            description="Ejecuta código Python/Pandas sobre 'df' para análisis cuantitativos y gráficos.",
            func=ejecutar_con_soporte_graficos,
        )

    except Exception as e:
        raise RuntimeError(f"Error al crear la herramienta de Pandas: {e}")


# Extrae metadatos del DataFrame (columnas, tipos, muestra) para el estado del agente
def obtener_metadata_df(df: pd.DataFrame) -> dict:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return {"columnas": [], "tipos": {}, "shape": (0, 0), "muestra": []}

    try:
        muestra_segura = df.head(5).fillna("").astype(str).to_dict(orient="records")

        return {
            "columnas": list(df.columns),
            "tipos": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "shape": df.shape,
            "muestra": muestra_segura,
        }
    except Exception as e:
        print(f"[herramientas] Error al extraer metadata del DataFrame: {e}")
        return {"columnas": [], "tipos": {}, "shape": (0, 0), "muestra": []}