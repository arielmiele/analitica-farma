"""
Lectura de los secretos de la aplicación. Ninguno tiene valor por defecto en el código.
"""
import os

import streamlit as st


class SecretoFaltante(RuntimeError):
    """El secreto pedido no está en st.secrets ni en las variables de entorno."""


def leer_secreto(seccion: str, clave: str, variable: str) -> str:
    """
    Devuelve el secreto de st.secrets[seccion][clave] o, si no está, de la variable de entorno.
    """
    try:
        valor = st.secrets.get(seccion, {}).get(clave, "")
    except FileNotFoundError:
        # Sin secrets.toml es una instalación válida: puede usar solo variables de entorno
        valor = ""
    valor = valor or os.getenv(variable, "")
    if not valor:
        raise SecretoFaltante(
            f"Falta configurar un secreto: agregá `{clave}` en la sección `[{seccion}]` de "
            f".streamlit/secrets.toml o definí la variable de entorno `{variable}`."
        )
    return valor
