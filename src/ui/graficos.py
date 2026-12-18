"""Cómo se muestran en pantalla las figuras de matplotlib."""
import io

import streamlit as st

# st.pyplot estira la figura a todo el ancho de la página. Acá cada una toma una fracción,
# según su tamaño, así acompaña a la ventana: una de 8 pulgadas ocupa la mitad.
PULGADAS_DE_ANCHO_COMPLETO = 12


def mostrar_figura(figura) -> None:
    imagen = io.BytesIO()
    figura.savefig(imagen, format="png", dpi=200, bbox_inches="tight")
    fraccion = min(figura.get_figwidth() / PULGADAS_DE_ANCHO_COMPLETO, 0.99)
    columna, _ = st.columns([fraccion, 1 - fraccion])
    columna.image(imagen.getvalue(), use_container_width=True)
