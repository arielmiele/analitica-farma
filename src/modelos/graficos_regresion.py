"""
Gráficos de evaluación de regresión: residuos y comparación de distribuciones.
"""
from typing import Optional

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

from src.audit.logger import log_audit
from src.modelos.estilo_graficos import PALETA_COLORES, dispersion, figura_de_error, referencia
from src.modelos.graficos_comparacion import curva_de_densidad, histograma


def generar_grafico_residuos(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    id_sesion: str,
    usuario: str,
    titulo: Optional[str] = None
) -> go.Figure:
    """
    Genera cuatro gráficos para analizar los residuos de un modelo de regresión.

    Args:
        y_true: Valores reales
        y_pred: Valores predichos por el modelo
        id_sesion (str): ID de la sesión actual para trazabilidad
        usuario (str): Usuario que ejecuta la operación
        titulo: Título del gráfico

    Returns:
        go.Figure: Figura con los cuatro paneles, o con el mensaje si hubo un error
    """
    try:
        y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
        residuos = y_true - y_pred
        puntos = {"mode": "markers", "opacity": 0.65, "marker": {"color": PALETA_COLORES["principal"], "size": 7}}

        fig = make_subplots(
            rows=2, cols=2, horizontal_spacing=0.12, vertical_spacing=0.16,
            subplot_titles=("Residuos y predicciones", "Distribución de residuos", "Q-Q de residuos", "Predicciones y valores reales"),
        )

        fig.add_trace(dispersion(y_pred, residuos, **puntos), row=1, col=1)
        fig.add_trace(referencia([y_pred.min(), y_pred.max()], [0, 0], "Sin error"), row=1, col=1)

        fig.add_trace(histograma(residuos, marker_color=PALETA_COLORES["principal"]), row=1, col=2)
        fig.add_vline(x=0, line_dash="dash", line_color=PALETA_COLORES["gris"], row=1, col=2)

        (teoricos, ordenados), (pendiente, ordenada, _) = stats.probplot(residuos)
        extremos = np.array([teoricos.min(), teoricos.max()])
        fig.add_trace(dispersion(teoricos, ordenados, **puntos), row=2, col=1)
        fig.add_trace(referencia(extremos, ordenada + pendiente * extremos, "Distribución normal"), row=2, col=1)

        rango = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
        fig.add_trace(dispersion(y_true, y_pred, **puntos), row=2, col=2)
        fig.add_trace(referencia(rango, rango, "Predicción perfecta"), row=2, col=2)

        ejes = [
            ("Valores predichos", "Residuos"), ("Residuos", "Frecuencia"),
            ("Cuantiles teóricos", "Residuos ordenados"), ("Valores reales", "Valores predichos"),
        ]
        for i, (eje_x, eje_y) in enumerate(ejes):
            fila, columna = divmod(i, 2)
            fig.update_xaxes(title_text=eje_x, row=fila + 1, col=columna + 1)
            fig.update_yaxes(title_text=eje_y, row=fila + 1, col=columna + 1)
        fig.update_layout(title=titulo or "Análisis de Residuos", height=720, showlegend=False, bargap=0)
        return fig
    except Exception as e:
        log_audit(
            usuario=usuario,
            accion="ERROR_RESIDUOS",
            entidad="visualizador",
            id_entidad="N/A",
            detalles=f"Error al generar gráfico de residuos: {str(e)}",
            id_sesion=id_sesion
        )
        return figura_de_error(f"Error al generar gráfico de residuos:\n{str(e)}")


def comparar_distribuciones(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    id_sesion: str,
    usuario: str,
    titulo: Optional[str] = None
) -> go.Figure:
    """
    Compara las distribuciones de valores reales y predichos para un modelo de regresión.

    Args:
        y_true: Valores reales
        y_pred: Valores predichos por el modelo
        id_sesion (str): ID de la sesión actual para trazabilidad
        usuario (str): Usuario que ejecuta la operación
        titulo: Título del gráfico

    Returns:
        go.Figure: Figura con los histogramas y las densidades, o con el mensaje si hubo un error
    """
    try:
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Histogramas", "Densidad estimada"))
        series = [
            ("Valores reales", np.asarray(y_true, dtype=float), PALETA_COLORES["principal"]),
            ("Predicciones", np.asarray(y_pred, dtype=float), PALETA_COLORES["secundario"]),
        ]
        for nombre, valores, color in series:
            fig.add_trace(
                histograma(valores, nombre, marker_color=color, opacity=0.6, legendgroup=nombre), row=1, col=1
            )
            densidad = curva_de_densidad(valores)
            if densidad is not None:
                fig.add_trace(go.Scatter(
                    x=densidad[0], y=densidad[1], mode="lines", name=nombre, line_color=color,
                    legendgroup=nombre, showlegend=False,
                ), row=1, col=2)

        fig.update_xaxes(title_text="Valores")
        fig.update_yaxes(title_text="Frecuencia", row=1, col=1)
        fig.update_yaxes(title_text="Densidad", row=1, col=2)
        fig.update_layout(title=titulo or "Comparación de Distribuciones", barmode="overlay", bargap=0, height=460)
        return fig
    except Exception as e:
        log_audit(
            usuario=usuario,
            accion="ERROR_DISTRIBUCIONES",
            entidad="visualizador",
            id_entidad="N/A",
            detalles=f"Error al comparar distribuciones: {str(e)}",
            id_sesion=id_sesion
        )
        return figura_de_error(f"Error al comparar distribuciones:\n{str(e)}")
