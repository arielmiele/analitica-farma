"""Cómo se muestran en pantalla los gráficos."""
import io

import streamlit as st
from matplotlib.text import Text

# st.pyplot estira la figura a todo el ancho de la página. Acá cada imagen toma una fracción,
# según su tamaño, así acompaña a la ventana.
PULGADAS_DE_ANCHO_COMPLETO = 12


def mostrar_figura(figura, *, alt: str, archivo: str | None = None) -> None:
    """
    Muestra una figura de Plotly con los colores del tema activo.

    Args:
        archivo (str): nombre, sin extensión, con el que se descarga; deja a la vista el botón
            de la cámara, que genera el PNG en el navegador
    """
    opciones = {"displaylogo": False}
    if archivo:
        opciones |= {
            "displayModeBar": True,
            "toImageButtonOptions": {"format": "png", "filename": archivo, "scale": 2},
        }
    st.plotly_chart(figura, width="stretch", alt=alt, config=opciones)


def mostrar_imagen(figura, *, alt: str) -> None:
    """Muestra una figura de matplotlib (las de SHAP), pintada con el fondo y el texto del tema."""
    _pintar(figura)
    imagen = io.BytesIO()
    figura.savefig(imagen, format="png", dpi=200, bbox_inches="tight")
    fraccion = min(figura.get_figwidth() / PULGADAS_DE_ANCHO_COMPLETO, 0.99)
    columna, _ = st.columns([fraccion, 1 - fraccion])
    columna.image(imagen.getvalue(), width="stretch", alt=alt)


def _pintar(figura) -> None:
    # Fondo sólido y no transparente: si se cambia de tema con la página abierta, la imagen conserva
    # el anterior hasta el próximo redibujo, y así se sigue leyendo
    tema = "dark" if st.context.theme.type == "dark" else "light"
    fondo = st.get_option(f"theme.{tema}.backgroundColor")
    texto = st.get_option(f"theme.{tema}.textColor")
    figura.set_facecolor(fondo)
    for ejes in figura.axes:
        ejes.set_facecolor(fondo)
        ejes.tick_params(colors=texto)
    for rotulo in figura.findobj(Text):
        rotulo.set_color(texto)
