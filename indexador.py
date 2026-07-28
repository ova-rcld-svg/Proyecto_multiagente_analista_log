"""
indexador.py
Lee los PDFs de ./data/estructura/ (info de la estructura del negocio),
los fragmenta y genera un índice FAISS local en ./vectorstore/db_logistica.
"""
import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS

from config import DATA_DIR, VECTORSTORE_DIR, EMBEDDING_MODEL

load_dotenv()

PATH_PDF = DATA_DIR
PATH_VECTORSTORE = VECTORSTORE_DIR


def crear_base_conocimiento():
    try:
        if not os.path.isdir(PATH_PDF):
            os.makedirs(PATH_PDF, exist_ok=True)
            print(f"[indexador] No existía la carpeta {PATH_PDF}, se creó vacía. "
                  f"Colocá ahí tus PDFs de estructura y volvé a correr este script.")
            return

        archivos_pdf = [f for f in os.listdir(PATH_PDF) if f.lower().endswith(".pdf")]
        if not archivos_pdf:
            print(f"[indexador] No se encontraron PDFs en {PATH_PDF}. "
                  f"No se generó ningún índice.")
            return

        # 1. Cargar documentos de la estructura del negocio
        docs = []
        for file in archivos_pdf:
            pdf_path = os.path.join(PATH_PDF, file)
            try:
                loader = PyPDFLoader(pdf_path)
                loaded_docs = loader.load()
                
                # Normalizar metadata para facilitar citaciones en el RAG
                for doc in loaded_docs:
                    doc.metadata["file_name"] = file
                    
                docs.extend(loaded_docs)
                print(f"[indexador] Cargado con éxito: {file} ({len(loaded_docs)} páginas)")
            except Exception as e:
                print(f"[indexador] Error al cargar {file}, se omitió: {e}")

        if not docs:
            print("[indexador] No se pudo extraer contenido de ningún PDF.")
            return

        # 2. Fragmentar textos (Chunking)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=150,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks = splitter.split_documents(docs)
        print(f"[indexador] Se generaron {len(chunks)} fragmentos.")

        # 3. Validar API Key de Google
        if not os.getenv("GOOGLE_API_KEY"):
            print("[indexador] ERROR: No se encontró GOOGLE_API_KEY en las variables de entorno.")
            return

        # 4. Crear Embeddings y guardar en FAISS
        embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
        vector_store = FAISS.from_documents(chunks, embeddings)

        os.makedirs(PATH_VECTORSTORE, exist_ok=True)
        vector_store.save_local(str(PATH_VECTORSTORE))
        print(f"[indexador] Base de conocimiento indexada con éxito en: {PATH_VECTORSTORE}")

    except Exception as e:
        print(f"[indexador] Error crítico al crear la base de conocimiento: {e}")


if __name__ == "__main__":
    crear_base_conocimiento()
