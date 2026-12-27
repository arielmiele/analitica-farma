"""Mensajes que tienen que sobrevivir a un st.rerun(): el de la propia acción o el de app.py."""
import streamlit as st

from src.state.estado import estado


def mostrar_avisos(seccion):
    """Returns: bool: si había algo para mostrar."""
    avisos = estado.tomar_avisos(seccion)
    for tipo, mensaje in avisos:
        getattr(st, tipo)(mensaje)
    return bool(avisos)
