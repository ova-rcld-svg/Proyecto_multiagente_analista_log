import json
import os
import re
import traceback
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, StateGraph

from estado import AgentState
from herramientas import (
    cargar_retriever,
    crear_herramienta_pandas,
    obtener_metadata_df,
)
from prompts import PROMPT_ANALISTA, PROMPT_ESPECIALISTA, PROMPT_TRIAJE


def cargar_env_del_proyecto() -> None:
    # Carga el archivo .env desde la raíz del proyecto
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dotenv_path = os.path.join(base_dir, ".env")
    if os.path.exists(dotenv_path):
        load_dotenv(dotenv_path=dotenv_path, override=False)
    else:
        load_dotenv(
            dotenv_path=os.path.join(base_dir, ".env.example"), override=False
        )


cargar_env_del_proyecto()


# --------------------------------------------------------------------------
# LLM
# --------------------------------------------------------------------------


def get_llm(temperature: float = 0.1):
    # Inicializa la instancia de ChatGroq
    groq_key = os.getenv("GROQ_API_KEY")

    if not groq_key:
        error_msg = (
            "No se encontró GROQ_API_KEY en el entorno. "
            "Copia .env.example a .env y agrega tu clave de Groq."
        )
        st.error(error_msg)
        raise RuntimeError(error_msg)

    try:
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            temperature=temperature,
            api_key=groq_key,
            timeout=10.0,
        )
    except Exception as e:
        st.error(f"No se pudo inicializar Groq: {e}")
        raise e


def _formatear_error_llm(e: Exception) -> str:
    # Formatea errores comunes de conectividad o credenciales de Groq
    texto = str(e).strip()
    if "Connection error" in texto or "APIConnectionError" in texto:
        return (
            "No se pudo contactar a Groq. Verificá la conexión de red, la"
            " clave de API y que el servicio esté disponible."
        )
    if "GROQ_API_KEY" in texto:
        return texto
    return f"Error al usar Groq: {texto}"


def _limpiar_json(texto: str) -> str:
    # Remueve bloques de formato en respuestas JSON
    return texto.replace("```json", "").replace("```", "").strip()


def _limpiar_codigo(texto: str) -> str:
    # Remueve bloques de código de respuestas Markdown
    texto = texto.strip()
    if texto.startswith("```"):
        texto = texto.split("```", 2)
        texto = texto[1] if len(texto) > 1 else texto[0]
        texto = texto.replace("python\n", "", 1).replace("python", "", 1)
    return texto.strip("` \n")


def _obtener_consulta_usuario(state: AgentState) -> str:
    # Extrae el primer mensaje enviado por el usuario
    for m in state.get("messages", []):
        if isinstance(m, HumanMessage):
            return m.content
    return ""


# --------------------------------------------------------------------------
# Nodos del grafo
# --------------------------------------------------------------------------


def nodo_triage(state: AgentState) -> dict:
    # Clasifica la consulta y detecta si faltan columnas indispensables
    try:
        llm = get_llm()
        consulta = _obtener_consulta_usuario(state)
        df_context = state.get("df_context", {})
        columnas = df_context.get("columnas", [])
        muestra = df_context.get("muestra", [])

        prompt = PROMPT_TRIAJE.format(
            columnas=columnas, muestra=muestra, consulta=consulta
        )
        respuesta = llm.invoke(prompt)
        data = json.loads(_limpiar_json(respuesta.content))
        faltantes = data.get("campos_faltantes", [])

        tipo = data.get("tipo_analisis", "desconocido")
        return {
            "missing_info": faltantes,
            "messages": [
                AIMessage(
                    content=f"[Triaje] Tipo de análisis detectado: {tipo}"
                )
            ],
        }

    except Exception as e:
        mensaje = _formatear_error_llm(e)
        st.warning(f"Error en triaje, continuando análisis: {mensaje}")
        return {
            "missing_info": [],
            "messages": [
                AIMessage(
                    content=(
                        f"[Triaje] Continuación automática. Motivo: {mensaje}"
                    )
                )
            ],
        }


def nodo_pedir_info(state: AgentState) -> dict:
    # Notifica al usuario en caso de faltar información técnica crítica
    faltantes = state.get("missing_info", [])
    mensaje = (
        "Para responder con precisión necesito información adicional. "
        f"No encontré en el archivo las siguientes columnas: {', '.join(faltantes)}. "
        "¿Podés subir un archivo que las incluya o aclarar de dónde sacar esa"
        " información?"
    )
    return {"messages": [AIMessage(content=mensaje)], "final_report": mensaje}


def nodo_analista_datos(state: AgentState) -> dict:
    # Ejecuta el análisis dinámico con Pandas sobre el DataFrame cargado
    try:
        df = st.session_state.get("df")
        if df is None:
            return {
                "messages": [
                    AIMessage(
                        content=(
                            "[Analista de datos] No se cargó un archivo"
                            " tabular. Se omite análisis de datos."
                        )
                    )
                ]
            }

        herramienta = crear_herramienta_pandas(df)
        llm = get_llm()
        consulta = _obtener_consulta_usuario(state)
        df_context = state.get("df_context", {})
        columnas = df_context.get("columnas", [])
        columna_fecha = df_context.get("columna_fecha_default", "Fe.contabilización")

        # Inyectamos el parámetro por defecto al prompt sin necesidad de UI/Sidebar
        consulta_con_contexto = (
            f"{consulta}\n"
            f"(Parámetro técnico: La columna de fecha por defecto es '{columna_fecha}'. "
            "Si la consulta requiere análisis temporal, buscala o mapeala dinámicamente)."
        )

        prompt = PROMPT_ANALISTA.format(columnas=columnas, consulta=consulta_con_contexto)
        codigo_sugerido = _limpiar_codigo(llm.invoke(prompt).content)

        # Ejecutar la herramienta personalizada con soporte para gráficos
        resultado = herramienta.func(codigo_sugerido)

        return {
            "messages": [
                AIMessage(
                    content=f"[Analista de datos] Resultado:\n{resultado}"
                )
            ]
        }

    except Exception as e:
        error_msg = f"[Analista de datos] Error al analizar los datos: {_formatear_error_llm(e)}"
        return {"messages": [AIMessage(content=error_msg)]}


def nodo_recuperador_rag(state: AgentState) -> dict:
    # Recupera contexto documental desde el índice FAISS
    try:
        retriever = st.session_state.get("retriever")
        consulta = _obtener_consulta_usuario(state)

        if retriever is None:
            return {
                "rag_context": (
                    "No hay base de conocimiento indexada (ejecutar"
                    " indexador.py)."
                )
            }

        documentos = retriever.invoke(consulta)
        contexto = "\n\n".join(doc.page_content for doc in documentos)
        return {
            "rag_context": (
                contexto
                or "No se encontró contexto relevante en la base de"
                " conocimiento."
            )
        }

    except Exception as e:
        return {"rag_context": f"No se pudo recuperar contexto: {e}"}


def nodo_especialista_logistico(state: AgentState) -> dict:
    # Genera el informe final consolidado en Markdown
    try:
        llm = get_llm(temperature=0.2)
        consulta = _obtener_consulta_usuario(state)
        rag_context = state.get("rag_context", "")

        resultado_analisis = (
            "\n".join(
                m.content
                for m in state.get("messages", [])
                if getattr(m, "content", "").startswith("[Analista de datos]")
            )
            or "No se realizó análisis de datos o no hay archivo adjunto."
        )

        prompt = PROMPT_ESPECIALISTA.format(
            rag_context=rag_context,
            resultado_analisis=resultado_analisis,
            consulta=consulta,
        )
        reporte = llm.invoke(prompt).content

        return {
            "final_report": reporte,
            "messages": [AIMessage(content=reporte)],
        }

    except Exception as e:
        error_msg = (
            f"No se pudo generar el reporte final: {_formatear_error_llm(e)}"
        )
        return {
            "final_report": error_msg,
            "messages": [AIMessage(content=error_msg)],
        }


# --------------------------------------------------------------------------
# Arista condicional
# --------------------------------------------------------------------------


def decidir_siguiente_paso(state: AgentState) -> str:
    # Determina si pedir datos o avanzar al análisis
    if state.get("missing_info"):
        return "pedir_info"
    return "analista_datos"


# --------------------------------------------------------------------------
# Construcción del grafo
# --------------------------------------------------------------------------


def construir_grafo():
    # Ensambla el flujo del agente
    grafo = StateGraph(AgentState)

    grafo.add_node("triage", nodo_triage)
    grafo.add_node("pedir_info", nodo_pedir_info)
    grafo.add_node("analista_datos", nodo_analista_datos)
    grafo.add_node("recuperador_rag", nodo_recuperador_rag)
    grafo.add_node("especialista_logistico", nodo_especialista_logistico)

    grafo.set_entry_point("triage")

    grafo.add_conditional_edges(
        "triage",
        decidir_siguiente_paso,
        {
            "pedir_info": "pedir_info",
            "analista_datos": "analista_datos",
        },
    )

    grafo.add_edge("pedir_info", END)
    grafo.add_edge("analista_datos", "recuperador_rag")
    grafo.add_edge("recuperador_rag", "especialista_logistico")
    grafo.add_edge("especialista_logistico", END)

    return grafo.compile()


# --------------------------------------------------------------------------
# Auxiliar para despliegue de UI
# --------------------------------------------------------------------------


def mostrar_reporte_con_graficos(reporte: str, mensajes: list):
    """Detecta si se generaron gráficos durante el análisis y los despliega en la interfaz."""
    path_grafico = None
    for m in mensajes:
        content = getattr(m, "content", "")
        match = re.search(r"\[GRAFICO_GENERADO:\s*(.*?)\]", content)
        if match:
            path_grafico = match.group(1).strip()
            break

    if not path_grafico:
        match = re.search(r"\[GRAFICO_GENERADO:\s*(.*?)\]", reporte)
        if match:
            path_grafico = match.group(1).strip()

    reporte_limpio = re.sub(r"\[GRAFICO_GENERADO:\s*.*?\]", "", reporte).strip()

    st.markdown(reporte_limpio)

    if path_grafico and os.path.exists(path_grafico):
        st.markdown("### 📊 Gráfico de Análisis")
        st.image(
            path_grafico,
            caption="Visualización generada por el agente",
            use_container_width=True,
        )


# --------------------------------------------------------------------------
# Streamlit UI
# --------------------------------------------------------------------------


def main():
    st.set_page_config(
        page_title="LogisticaAI - Agente de Planificación", layout="wide"
    )
    st.title("🚚 LogisticaAI - Agente de Planificación Logística")

    if "retriever" not in st.session_state:
        st.session_state["retriever"] = cargar_retriever()

    archivo = st.file_uploader(
        "Subí un archivo Excel o CSV (Opcional)", type=["csv", "xlsx", "xls"]
    )

    if archivo is not None:
        try:
            if archivo.name.endswith(".csv"):
                df = pd.read_csv(archivo)
            else:
                df = pd.read_excel(archivo)

            st.session_state["df"] = df
            st.success(
                f"Archivo cargado correctamente: {df.shape[0]} filas x"
                f" {df.shape[1]} columnas."
            )
            st.dataframe(df.head(10))

        except Exception as e:
            st.error(f"No se pudo leer el archivo: {e}")

    consulta = st.text_area(
        "¿Qué necesitás analizar?",
        placeholder=(
            "Ej: ¿Qué productos tienen stock inmovilizado o cuál es la"
            " normativa de empaque?"
        ),
    )

    if st.button("Analizar", type="primary"):
        if not consulta.strip():
            st.warning("Escribí una consulta antes de analizar.")
        else:
            try:
                df = st.session_state.get("df")
                if df is not None:
                    df_context = obtener_metadata_df(df)
                    # Parámetro de columna por defecto enviado directamente al contexto del nodo
                    df_context["columna_fecha_default"] = "Fe.contabilización"
                else:
                    df_context = {
                        "columnas": [],
                        "tipos": {},
                        "shape": (0, 0),
                        "muestra": [],
                        "columna_fecha_default": "Fe.contabilización",
                    }

                estado_inicial: AgentState = {
                    "messages": [HumanMessage(content=consulta)],
                    "df_context": df_context,
                    "rag_context": "",
                    "missing_info": [],
                    "final_report": "",
                }

                grafo = construir_grafo()
                with st.spinner("El agente está analizando tu consulta..."):
                    resultado = grafo.invoke(estado_inicial)

                st.markdown("---")

                reporte_final = resultado.get(
                    "final_report", "No se generó un reporte."
                )
                mensajes_grafo = resultado.get("messages", [])
                mostrar_reporte_con_graficos(reporte_final, mensajes_grafo)

                with st.expander("Ver traza de mensajes del agente"):
                    for m in mensajes_grafo:
                        st.write(f"**{m.__class__.__name__}**: {m.content}")

            except Exception as e:
                st.error(f"Ocurrió un error durante el análisis: {e}")
                st.code(traceback.format_exc())


if __name__ == "__main__":
    main()