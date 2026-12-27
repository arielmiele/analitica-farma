"""Página de inicio: qué se puede hacer y un botón para seguir por donde corresponde."""
import streamlit as st

from src.state import flujo
from src.state.estado import estado


def mostrar(paginas):
    """
    Args:
        paginas (dict): st.Page de cada paso, por id
    """
    st.title(f":material/science: Analítica Farma · {estado.usuario_nombre}")
    st.write(
        "Análisis de datos de procesos farmacéuticos: cargar y validar datos, "
        "entrenar y comparar modelos de machine learning, explicarlos y exportar un reporte en PDF."
    )
    st.write("El menú de la izquierda muestra los pasos y por cuál se sigue. Los marcados como opcionales se pueden omitir.")
    pendiente = flujo.primero_pendiente()
    if estado.df is None:
        etiqueta = ":material/database_upload: Cargar datos"
    else:
        etiqueta = f"Continuar: {pendiente.titulo.lower()}"
    if st.button(etiqueta, type="primary"):
        st.switch_page(paginas[pendiente.id])
