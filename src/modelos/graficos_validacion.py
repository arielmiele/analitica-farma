"""Gráficos de la validación cruzada de un modelo: curva de aprendizaje y puntaje por partición."""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.modelos.diagnostico_ajuste import BRECHA_MODERADA
from src.modelos.estilo_graficos import PALETA_COLORES, referencia


def _translucido(color: str) -> str:
    """El color de una curva, transparente, para su banda."""
    rojo, verde, azul = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({rojo},{verde},{azul},0.2)"


def _curva(x, y, nombre: str, color: str, **opciones) -> go.Scatter:
    return go.Scatter(
        x=x, y=y, name=nombre, mode="lines+markers", line={"color": color, "width": 2}, marker={"size": 6},
        hovertemplate=f"{nombre} con %{{x}} filas: %{{y:.4f}}<extra></extra>", **opciones,
    )


def _banda(x: list, media: list, desviacion: list, color: str) -> go.Scatter:
    """Una desviación por encima y por debajo de la curva."""
    media, desviacion = np.asarray(media), np.asarray(desviacion)
    return go.Scatter(
        x=[*x, *x[::-1]], y=[*(media + desviacion), *(media - desviacion)[::-1]],
        fill="toself", fillcolor=_translucido(color), line={"width": 0}, mode="lines",
        showlegend=False, hoverinfo="skip",
    )


def grafico_curvas(curvas: dict, metrica: str) -> go.Figure:
    """Arriba, el puntaje de entrenamiento y validación al sumar filas; abajo, la brecha entre los dos."""
    filas = curvas["train_sizes"]
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12, row_heights=[0.6, 0.4],
        subplot_titles=(f"{metrica} al entrenar con más filas", "Brecha: entrenamiento menos validación"),
    )
    for nombre, clave, color in [
        ("Entrenamiento", "train", PALETA_COLORES["principal"]),
        ("Validación", "validation", PALETA_COLORES["secundario"]),
    ]:
        media = curvas[f"{clave}_scores_mean"]
        fig.add_trace(_banda(filas, media, curvas[f"{clave}_scores_std"], color), row=1, col=1)
        fig.add_trace(_curva(filas, media, nombre, color), row=1, col=1)
    fig.add_trace(_curva(filas, curvas["overfitting_gap"], "Brecha", PALETA_COLORES["terciario"]), row=2, col=1)
    fig.add_trace(
        referencia([filas[0], filas[-1]], [BRECHA_MODERADA] * 2, f"Límite de sobreajuste ({BRECHA_MODERADA:.2f})"),
        row=2, col=1,
    )
    fig.update_layout(height=560, margin_t=40, legend={"orientation": "h", "y": -0.16, "x": 0})
    fig.update_xaxes(title_text="Filas de entrenamiento", row=2, col=1)
    fig.update_yaxes(title_text=metrica, row=1, col=1)
    fig.update_yaxes(title_text="Brecha", row=2, col=1)
    return fig


def grafico_particiones(puntajes: list, metrica: str) -> go.Figure:
    """El puntaje de cada partición, con la media como referencia."""
    particiones = [str(i) for i in range(1, len(puntajes) + 1)]
    fig = go.Figure(go.Bar(
        x=particiones, y=puntajes, marker_color=PALETA_COLORES["principal"], width=0.6,
        texttemplate="%{y:.4f}", textposition="inside", insidetextanchor="start",  # arriba los taparía la media
        hovertemplate="Partición %{x}: %{y:.4f}<extra></extra>",
    ))
    fig.add_hline(y=float(np.mean(puntajes)), line={"color": PALETA_COLORES["gris"], "dash": "dash"})
    fig.update_layout(
        title=f"{metrica} en cada partición (línea: media)", xaxis_title="Partición", yaxis_title=metrica, height=380,
    )
    fig.update_xaxes(type="category")
    return fig
