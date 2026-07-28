import os
from dotenv import load_dotenv
from pydantic import SecretStr

# Cargamos las variables de entorno
base_dir = os.path.dirname(os.path.abspath(__file__))
dotenv_path = os.path.join(base_dir, ".env")

if os.path.exists(dotenv_path):
    load_dotenv(dotenv_path=dotenv_path, override=False)
else:
    load_dotenv()


def run_groq_check() -> None:
    """Ejecuta las comprobaciones de entorno y conexión a Groq."""
    groq_key = os.getenv("GROQ_API_KEY")

    print("--- VERIFICACIÓN DE ENTORNO ---")
    if not groq_key:
        print("ERROR: GROQ_API_KEY no está definida en el entorno ni en el archivo .env")
        return

    key_preview = f"{groq_key[:6]}...{groq_key[-4:]}" if len(groq_key) > 10 else "***"
    print(f"GROQ_API_KEY detectada: {key_preview}")

    print("\n--- PROBANDO CONEXIÓN A GROQ ---")
    try:
        from langchain_groq import ChatGroq

        model_name = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        print(f"Probando modelo: {model_name}")

        llm = ChatGroq(
            model=model_name,
            temperature=0.1,
            api_key=SecretStr(groq_key),
        )

        respuesta = llm.invoke("Responde únicamente con la palabra: OK")
        print("¡Conexión exitosa!")

        # Casteo seguro a str para evitar reportUnknownMemberType de Pylance
        texto_respuesta = str(respuesta.content).strip()
        print(f"Respuesta del modelo: {texto_respuesta}")

    except ImportError:
        print("ERROR: El paquete 'langchain-groq' no está instalado en el entorno.")
        print("Solución: Ejecutá 'pip install langchain-groq'")
    except Exception as e:
        print(f"ERROR de conexión/autenticación con Groq:\n{e}")


if __name__ == "__main__":
    run_groq_check()