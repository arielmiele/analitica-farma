"""Pestañas que dibujan solo la que se ve."""
import streamlit as st


def mostrar(vistas: dict, clave: str) -> None:
    """
    Sin esto Streamlit ejecuta el contenido de todas en cada redibujo. A cambio, elegir otra
    redibuja la página, y los controles de una pestaña que no se ve pierden su valor salvo que
    tengan `key` y `persist_state`.

    Args:
        vistas: {título de la pestaña: función sin argumentos que la dibuja}
        clave: key de Streamlit; en la sesión guarda el título de la pestaña elegida
    """
    pestanas = st.tabs(list(vistas), key=clave, on_change="rerun")
    for pestana, dibujar in zip(pestanas, vistas.values(), strict=True):
        if pestana.open:
            with pestana:
                dibujar()
