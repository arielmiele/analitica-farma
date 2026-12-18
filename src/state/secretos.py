"""
Único módulo que lee st.secrets. Ningún secreto tiene valor por defecto en el código.
"""
import os

import streamlit as st

from src.config import ajustes


class SecretoFaltante(RuntimeError):
    """El secreto pedido no está en st.secrets ni en las variables de entorno."""


def _leer_de_secrets(seccion: str, clave: str) -> str:
    """Valor de st.secrets[seccion][clave], o cadena vacía si no está."""
    try:
        return st.secrets.get(seccion, {}).get(clave, "")
    except FileNotFoundError:
        # Sin secrets.toml es una instalación válida: puede usar solo variables de entorno
        return ""


def cargar_configuracion() -> None:
    """Pasa a src/config/ajustes.py lo que haya en secrets y necesiten las capas de abajo."""
    ajustes.configurar(
        backend=_leer_de_secrets("general", "DB_BACKEND"),
        supabase_url=_leer_de_secrets("supabase", "url"),
        supabase_key=_leer_de_secrets("supabase", "key"),
        clave_modelos=_leer_de_secrets("auth", "model_key"),
    )


def leer_secreto(seccion: str, clave: str, variable: str) -> str:
    """
    Devuelve el secreto de st.secrets[seccion][clave] o, si no está, de la variable de entorno.
    """
    valor = _leer_de_secrets(seccion, clave) or os.getenv(variable, "")
    if not valor:
        raise SecretoFaltante(
            f"Falta configurar un secreto: agregá `{clave}` en la sección `[{seccion}]` de "
            f".streamlit/secrets.toml o definí la variable de entorno `{variable}`."
        )
    return valor
