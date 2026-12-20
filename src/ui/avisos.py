"""Mensajes que se dejan antes de st.rerun() y se muestran en el dibujo siguiente."""
import streamlit as st

from src.state.estado import estado


def mostrar_avisos(seccion):
    for tipo, mensaje in estado.tomar_avisos(seccion):
        getattr(st, tipo)(mensaje)
