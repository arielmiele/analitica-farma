"""
Barra de progreso para los cálculos largos.

El dominio no conoce Streamlit: recibe una función `al_avanzar(hecho, total, texto)` y esta
la conecta con `st.progress`. No hay «Cancelar»: tocar otro control corta el cálculo.
"""
import time
from contextlib import contextmanager

import streamlit as st


@contextmanager
def barra_de_progreso(texto_inicial: str, con_tiempo_restante: bool = False):
    """
    Muestra una barra mientras dura el bloque y la quita al salir, también si falla.

    Con `con_tiempo_restante` agrega una estimación: solo sirve cuando las partes tardan parecido
    (filas de SHAP), no cuando cada modelo tarda distinto.
    """
    barra = st.progress(0.0, text=texto_inicial)
    inicio = time.monotonic()

    def al_avanzar(hecho: int, total: int, texto: str) -> None:
        if total <= 0:
            return
        if con_tiempo_restante:
            texto = f"{texto}: {hecho} de {total} filas"
            if 0 < hecho < total:
                restante = (time.monotonic() - inicio) / hecho * (total - hecho)
                texto += f" · faltan unos {max(1, round(restante))} s"
        barra.progress(min(hecho / total, 1.0), text=texto)

    try:
        yield al_avanzar
    finally:
        barra.empty()
