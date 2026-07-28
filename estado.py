"""
estado.py
Define el estado compartido que fluye entre los nodos del grafo de LangGraph
para el agente de planificación logística.
"""
from typing import TypedDict, Annotated, List, Dict, Any
import operator


class AgentState(TypedDict):
    """
    Estado del agente.

    - messages: historial de mensajes de la conversación. Se acumula (no se
      pisa) gracias a Annotated[..., operator.add], para que cada nodo pueda
      agregar sus propios mensajes sin perder los anteriores.
    - df_context: metadata del Excel/CSV cargado (columnas, tipos de dato,
      shape y una muestra de filas), usada por el triaje y el analista.
    - rag_context: texto recuperado de la base de conocimiento local (FAISS)
      con información de la estructura del negocio (depósitos, políticas,
      umbrales, procesos).
    - missing_info: lista de campos/columnas que el nodo de triaje detectó
      como faltantes o insuficientes para responder la consulta.
    - final_report: reporte final en Markdown generado por el especialista
      logístico (Informe / Fundamento / Recomendaciones).
    """
    messages: Annotated[List[Any], operator.add]
    df_context: Dict[str, Any]
    rag_context: str
    missing_info: List[str]
    final_report: str
