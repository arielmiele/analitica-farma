"""Página de inicio: en qué está la sesión y un botón para seguir por donde corresponde."""
import streamlit as st

from src.state import flujo
from src.state.estado import estado


def mostrar(paginas):
    """
    Args:
        paginas (dict): st.Page de cada paso, por id
    """
    st.title(f":material/science: Analítica Farma · {estado.usuario_nombre}")
    st.write("Análisis de datos de procesos farmacéuticos, desde el CSV hasta el reporte en PDF.")
    pendiente = flujo.primero_pendiente()
    with st.container(border=True):
        st.markdown(f"**Dataset:** {_dataset()}")
        st.markdown(f"**Modelo:** {_modelo()}")
        st.markdown(f"**Paso pendiente:** {_paso(pendiente)}")
    if estado.df is None:
        etiqueta = ":material/database_upload: Cargar datos"
    else:
        etiqueta = f"Continuar: {pendiente.titulo.lower()}"
    if st.button(etiqueta, type="primary"):
        st.switch_page(paginas[pendiente.id])


def _dataset():
    if estado.df is None:
        return "sin cargar"
    filas, columnas = estado.df.shape
    return f"{estado.filename} · {filas} filas × {columnas} columnas"


def _modelo():
    if estado.modelo_final:
        return estado.modelo_final["modelo_recomendado"]["nombre"]
    return "entrenados, sin elegir" if estado.resultados_benchmarking else "sin entrenar"


def _paso(pendiente):
    # Con todo hecho, el primero pendiente es el último obligatorio
    if flujo.hecho(pendiente.id):
        return "ninguno: el reporte ya está generado"
    return f"{flujo.numero(pendiente.id)}. {pendiente.titulo}"
