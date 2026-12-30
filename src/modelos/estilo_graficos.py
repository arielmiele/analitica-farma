"""
Colores y piezas comunes de los gráficos.

El fondo, los textos y la grilla no se definen acá: Streamlit los toma del tema activo
(`.streamlit/config.toml`), así cada gráfico acompaña al claro y al oscuro.
"""
import plotly.graph_objects as go

# Los mismos de `chartCategoricalColors` en config.toml, donde los toman los gráficos que no fijan
# color; un test comprueba que coincidan. El orden importa: separa los tonos vecinos para que se
# distingan también con daltonismo, y todos contrastan al menos 3:1 con los dos fondos.
SERIES = ["#1a8fa6", "#cc7722", "#c9487a", "#b8860b", "#6f63d2", "#5b9a4a"]

PALETA_COLORES = {
    "principal": SERIES[0],
    "secundario": SERIES[1],
    "terciario": SERIES[2],
    "gris": "#80868b",  # líneas de referencia
}

# A partir de acá los puntos se dibujan con WebGL: en SVG el navegador se vuelve lento
_PUNTOS_EN_SVG = 1000

_TRAZOS = ["solid", "dash", "dot"]


def estilo_de_serie(posicion: int) -> dict:
    """Color y trazo de una curva. Si hay más curvas que colores, cambia el trazo y no se confunden."""
    vuelta, indice = divmod(posicion, len(SERIES))
    return {"color": SERIES[indice], "dash": _TRAZOS[vuelta % len(_TRAZOS)]}


def dispersion(x, y, **opciones):
    """Puntos o líneas, con WebGL si son muchos."""
    clase = go.Scattergl if len(x) > _PUNTOS_EN_SVG else go.Scatter
    return clase(x=x, y=y, **opciones)


def referencia(x, y, nombre: str, **opciones) -> go.Scatter:
    """Línea punteada gris contra la que se compara."""
    return go.Scatter(
        x=x, y=y, mode="lines", name=nombre, line={"color": PALETA_COLORES["gris"], "dash": "dash"}, **opciones
    )


def figura_de_error(mensaje: str) -> go.Figure:
    """Lo que se muestra en lugar de un gráfico que no se pudo generar."""
    figura = go.Figure()
    figura.add_annotation(text=mensaje.replace("\n", "<br>"), showarrow=False, x=0.5, y=0.5, xref="paper", yref="paper")
    figura.update_xaxes(visible=False)
    figura.update_yaxes(visible=False)
    return figura
