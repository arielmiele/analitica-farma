"""Gráficos de barras y distribuciones para comparar modelos y mirar la variable objetivo."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

from src.modelos.criterios import MENOR_ES_MEJOR
from src.modelos.estilo_graficos import PALETA_COLORES, dispersion, estilo_de_serie, referencia

_MAXIMO_DE_INTERVALOS = 50


def histograma(valores, nombre: str = "", **opciones) -> go.Bar:
    """Se cuenta acá y no en el navegador: así no viajan todos los valores."""
    conteos, bordes = np.histogram(valores, bins=_intervalos(valores))
    return go.Bar(
        x=(bordes[:-1] + bordes[1:]) / 2, y=conteos, width=np.diff(bordes), name=nombre,
        hovertemplate="%{x:.4g}: %{y}<extra></extra>", **opciones,
    )


def _intervalos(valores) -> int:
    """Los que propone numpy, con un tope: un valor extremo pediría miles."""
    return min(len(np.histogram_bin_edges(valores, bins="auto")) - 1, _MAXIMO_DE_INTERVALOS)


def curva_de_densidad(valores) -> tuple | None:
    """Puntos (x, y) de la densidad estimada; None si no se puede estimar (valores todos iguales)."""
    valores = np.asarray(valores, dtype=float)
    if len(valores) < 2 or np.ptp(valores) == 0:
        return None
    margen = np.ptp(valores) * 0.1
    x = np.linspace(valores.min() - margen, valores.max() + margen, 200)
    return x, stats.gaussian_kde(valores)(x)


def grafico_clases(y: pd.Series, variable: str) -> go.Figure:
    conteos = y.value_counts()
    fig = go.Figure(go.Bar(
        x=conteos.index.astype(str), y=conteos.to_numpy(), text=conteos.to_numpy(), marker_color=PALETA_COLORES["principal"]
    ))
    fig.update_layout(title=f"Distribución de clases - {variable}", xaxis_title="Clase", yaxis_title="Conteo")
    fig.update_xaxes(type="category")  # las clases numéricas no son una escala
    return fig


def grafico_valores(y: pd.Series, variable: str) -> go.Figure:
    valores = y.dropna().to_numpy(dtype=float)
    barras = histograma(valores, "Frecuencia", marker_color=PALETA_COLORES["principal"], opacity=0.6)
    fig = go.Figure(barras)
    densidad = curva_de_densidad(valores)
    if densidad is not None:
        x, y_densidad = densidad
        # La densidad integra 1: se lleva a la escala de los conteos
        fig.add_scatter(
            x=x, y=y_densidad * len(valores) * barras.width[0], mode="lines", name="Densidad estimada",
            line_color=PALETA_COLORES["principal"], hoverinfo="skip",
        )
    fig.update_layout(
        title=f"Distribución de valores - {variable}", xaxis_title=variable, yaxis_title="Frecuencia",
        bargap=0, showlegend=False,
    )
    return fig


def grafico_ranking(modelos: list, metrica: str, etiqueta: str, descendente: bool) -> go.Figure:
    """Barras horizontales con el valor de una métrica en cada modelo que la tenga; el primero, arriba."""
    nombres_valores = sorted(
        ((m["nombre"], m["metricas"][metrica]) for m in modelos if pd.notna(m["metricas"].get(metrica))),
        key=lambda par: par[1],
        reverse=descendente,
    )
    return barras_horizontales(
        [nombre for nombre, _ in nombres_valores], [valor for _, valor in nombres_valores],
        titulo=f"Comparación de modelos por {etiqueta}", eje=etiqueta,
    )


def barras_horizontales(nombres: list, valores: list, *, titulo: str, eje: str) -> go.Figure:
    """Una barra por nombre, en el orden recibido de arriba hacia abajo."""
    fig = go.Figure(go.Bar(
        x=valores, y=nombres, orientation="h", marker_color=PALETA_COLORES["principal"],
        texttemplate="%{x:.4f}", textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:.4f}<extra></extra>",
    ))
    fig.update_layout(title=titulo, xaxis_title=eje, height=max(300, 130 + 32 * len(nombres)))
    fig.update_yaxes(type="category", autorange="reversed", automargin=True)
    return fig


def grafico_metricas(metricas: dict, etiquetas: dict, tipo_problema: str) -> go.Figure:
    """Las métricas de prueba de un modelo; `etiquetas` dice cuáles y con qué nombre."""
    fig = go.Figure(go.Bar(
        x=list(etiquetas.values()), y=[metricas[clave] for clave in etiquetas], width=0.5,
        marker_color=PALETA_COLORES["principal"], texttemplate="%{y:.4f}", textposition="outside", cliponaxis=False,
        hovertemplate="%{x}: %{y:.4f}<extra></extra>",
    ))
    fig.update_layout(title="Métricas con los datos de prueba", yaxis_title="Valor", height=380)
    if tipo_problema == "clasificacion":
        fig.update_yaxes(range=[0, 1.1])
    return fig


def grafico_predicciones(datos_comparacion: dict) -> go.Figure:
    """Predicho contra real de varios modelos de regresión, con la diagonal de referencia."""
    rango = datos_comparacion["rango_referencia"]
    extremos = [rango["min"], rango["max"]]
    fig = go.Figure()
    for i, (nombre, datos) in enumerate(datos_comparacion["datos_modelos"].items()):
        fig.add_trace(dispersion(
            datos["x"], datos["y"], mode="markers", name=nombre, opacity=0.7,
            marker={"color": estilo_de_serie(i)["color"], "size": 8, "symbol": i},  # el símbolo también los distingue
        ))
    fig.add_trace(referencia(extremos, extremos, "Predicción perfecta"))
    fig.update_layout(
        title="Comparación de predicciones", xaxis_title="Valores reales", yaxis_title="Valores predichos", height=500
    )
    return fig


def grafico_por_modelo(tabla: pd.DataFrame, criterios: dict, tipo_problema: str) -> go.Figure:
    """Los puntajes de cada modelo, a partir de la tabla de la recomendación. `criterios`: clave y etiqueta."""
    modelos = tabla["Modelo"].tolist()
    if tipo_problema == "clasificacion":
        fig = go.Figure([
            go.Bar(
                x=modelos, y=tabla[etiqueta], name=etiqueta, marker_color=estilo_de_serie(i)["color"],
                hovertemplate="%{x}: %{y:.4f}",
            )
            for i, etiqueta in enumerate(criterios.values())
        ])
        fig.update_layout(title="Puntajes de validación cruzada por modelo", barmode="group", height=480)
        fig.update_yaxes(range=[0, 1.05])
        return fig

    # Un panel por métrica: tienen escalas distintas
    titulos = [
        f"{etiqueta} ({'menor' if clave in MENOR_ES_MEJOR else 'mayor'} es mejor)" for clave, etiqueta in criterios.items()
    ]
    fig = make_subplots(rows=1, cols=len(criterios), subplot_titles=titulos)
    for i, etiqueta in enumerate(criterios.values(), start=1):
        fig.add_trace(go.Bar(
            x=modelos, y=tabla[etiqueta], name=etiqueta, marker_color=PALETA_COLORES["principal"],
            hovertemplate="%{x}: %{y:.4f}<extra></extra>",
        ), row=1, col=i)
    fig.update_layout(showlegend=False, height=420, margin_t=50)
    fig.update_xaxes(tickangle=-45)
    return fig
