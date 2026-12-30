"""
Gráficos de evaluación de clasificación: matriz de confusión, curvas ROC y precisión-recall.
"""
from typing import Any, Dict, List, Literal, Optional

import numpy as np
import plotly.graph_objects as go
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve
from sklearn.utils.multiclass import unique_labels

from src.audit.logger import log_audit
from src.modelos.estilo_graficos import dispersion, estilo_de_serie, figura_de_error, referencia
from src.modelos.evaluador import posiciones_con_curva


def generar_matriz_confusion(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    id_sesion: str,
    usuario: str,
    clases: Optional[List[str]] = None,
    normalizar: Optional[Literal['true', 'pred', 'all']] = None,
    titulo: Optional[str] = None,
    etiquetas: Optional[List] = None,
) -> go.Figure:
    """
    Genera una matriz de confusión para un modelo de clasificación.

    Args:
        y_true: Valores reales de las clases
        y_pred: Valores predichos por el modelo
        id_sesion (str): ID de la sesión actual para trazabilidad
        usuario (str): Usuario que ejecuta la operación
        clases: Lista de nombres de las clases (opcional), una por etiqueta y en su orden
        normalizar: Tipo de normalización ('true', 'pred', 'all' o None)
        titulo: Título del gráfico
        etiquetas: Etiquetas de filas y columnas, en orden. Sin ellas, las que aparecen en
            y_true o en y_pred; quien pase nombres debe pasar también las etiquetas, porque
            el modelo puede predecir una clase que no está en y_true

    Returns:
        go.Figure: Figura con la matriz de confusión
    """
    try:
        etiquetas = unique_labels(y_true, y_pred) if etiquetas is None else etiquetas
        nombres = [str(n) for n in (etiquetas if clases is None else clases)]
        matriz = confusion_matrix(y_true, y_pred, labels=etiquetas, normalize=normalizar)

        # Sin `colorscale`: la escala sale del tema, que en el oscuro va de oscuro a claro
        fig = go.Figure(go.Heatmap(
            z=matriz, x=nombres, y=nombres, zmin=0, xgap=2, ygap=2,
            texttemplate="%{z:.2f}" if normalizar else "%{z}", textfont_size=16,
            hovertemplate="Real: %{y}<br>Predicha: %{x}<br>%{z}<extra></extra>",
            colorbar_title_text="Proporción" if normalizar else "Conteo",
        ))
        fig.update_layout(
            title=titulo or "Matriz de Confusión", xaxis_title="Clase predicha", yaxis_title="Clase real", height=480
        )
        fig.update_xaxes(type="category", showgrid=False)
        fig.update_yaxes(type="category", showgrid=False, autorange="reversed")
        return fig
    except Exception as e:
        log_audit(
            usuario=usuario,
            accion="ERROR_MATRIZ_CONFUSION",
            entidad="visualizador",
            id_entidad="N/A",
            detalles=f"Error al generar matriz de confusión: {str(e)}",
            id_sesion=id_sesion
        )
        return figura_de_error(f"Error al generar matriz de confusión:\n{str(e)}")


def _curva(x, y, nombre: str, posicion: int):
    """Una curva con su área en la leyenda."""
    return dispersion(
        x, y, mode="lines", name=f"{nombre} (AUC = {auc(x, y):.3f})", line=estilo_de_serie(posicion)
    )


def _color_de_la_clase(posicion: int, etiquetas: List) -> int:
    """En binario hay una sola curva, la de la segunda clase, y lleva el color principal."""
    return 0 if len(etiquetas) == 2 else posicion


def _con_ejes_roc(fig: go.Figure, titulo: str) -> go.Figure:
    fig.update_layout(
        title=titulo, xaxis_title="Tasa de Falsos Positivos", yaxis_title="Tasa de Verdaderos Positivos",
        height=480, showlegend=True,
    )
    fig.update_xaxes(range=[-0.01, 1.01])
    fig.update_yaxes(range=[0, 1.03])
    return fig


def generar_curva_roc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    id_sesion: str,
    usuario: str,
    etiquetas: List,
    clases: Optional[List[str]] = None,
    titulo: Optional[str] = None
) -> go.Figure:
    """
    Genera la curva ROC de un modelo de clasificación.

    Args:
        y_true: Valores reales de las clases
        y_prob: Matriz de probabilidades, una columna por clase del modelo
        id_sesion (str): ID de la sesión actual para trazabilidad
        usuario (str): Usuario que ejecuta la operación
        etiquetas: Clases del modelo (classes_), en el orden de las columnas de y_prob
        clases: Nombres de esas clases, para la leyenda (opcional)
        titulo: Título del gráfico

    Returns:
        go.Figure: en binario, la curva de la segunda clase; en multiclase, una por cada
        clase que se puede trazar (contra el resto)
    """
    try:
        nombres = clases or [str(e) for e in etiquetas]
        fig = go.Figure()
        for i in posiciones_con_curva(y_true, etiquetas):
            fpr, tpr, _ = roc_curve(y_true == etiquetas[i], y_prob[:, i])
            fig.add_trace(_curva(fpr, tpr, nombres[i], _color_de_la_clase(i, etiquetas)))
        fig.add_trace(referencia([0, 1], [0, 1], "Aleatorio (AUC = 0.5)"))
        return _con_ejes_roc(fig, titulo or "Curva ROC")
    except Exception as e:
        log_audit(
            usuario=usuario,
            accion="ERROR_CURVA_ROC",
            entidad="visualizador",
            id_entidad="N/A",
            detalles=f"Error al generar curva ROC: {str(e)}",
            id_sesion=id_sesion
        )
        return figura_de_error(f"Error al generar curva ROC:\n{str(e)}")


def generar_curva_precision_recall(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    id_sesion: str,
    usuario: str,
    etiquetas: List,
    clases: Optional[List[str]] = None,
    titulo: Optional[str] = None
) -> go.Figure:
    """
    Genera la curva Precision-Recall de un modelo de clasificación.

    Args:
        y_true: Valores reales de las clases
        y_prob: Matriz de probabilidades, una columna por clase del modelo
        id_sesion (str): ID de la sesión actual para trazabilidad
        usuario (str): Usuario que ejecuta la operación
        etiquetas: Clases del modelo (classes_), en el orden de las columnas de y_prob
        clases: Nombres de esas clases, para la leyenda (opcional)
        titulo: Título del gráfico

    Returns:
        go.Figure: en binario, la curva de la segunda clase; en multiclase, una por cada
        clase que se puede trazar (contra el resto)
    """
    try:
        nombres = clases or [str(e) for e in etiquetas]
        fig = go.Figure()
        for i in posiciones_con_curva(y_true, etiquetas):
            precision, recall, _ = precision_recall_curve(y_true == etiquetas[i], y_prob[:, i])
            fig.add_trace(_curva(recall, precision, nombres[i], _color_de_la_clase(i, etiquetas)))
        fig.update_layout(
            title=titulo or "Curva Precision-Recall", xaxis_title="Recall", yaxis_title="Precision",
            height=480, showlegend=True,
        )
        fig.update_xaxes(range=[-0.01, 1.01])
        fig.update_yaxes(range=[0, 1.03])
        return fig
    except Exception as e:
        log_audit(
            usuario=usuario,
            accion="ERROR_CURVA_PR",
            entidad="visualizador",
            id_entidad="N/A",
            detalles=f"Error al generar curva Precision-Recall: {str(e)}",
            id_sesion=id_sesion
        )
        return figura_de_error(f"Error al generar curva Precision-Recall:\n{str(e)}")


def comparar_modelos_roc(
    modelos: Dict[str, Dict[str, Any]],
    X_test: np.ndarray,
    y_test: np.ndarray,
    id_sesion: str,
    usuario: str,
    titulo: Optional[str] = None
) -> go.Figure:
    """
    Compara múltiples modelos de clasificación binaria mediante curvas ROC.

    Args:
        modelos: Diccionario con los modelos a comparar (nombre: modelo entrenado)
        X_test: Datos de prueba
        y_test: Etiquetas reales
        id_sesion (str): ID de la sesión actual para trazabilidad
        usuario (str): Usuario que ejecuta la operación
        titulo: Título del gráfico

    Returns:
        go.Figure: Figura con la comparación de curvas ROC
    """
    try:
        fig = go.Figure()
        for i, (nombre, modelo_info) in enumerate(modelos.items()):
            modelo = modelo_info.get("modelo")
            if not modelo:
                continue

            # Obtener probabilidades predichas
            try:
                y_prob = modelo.predict_proba(X_test)

                # La clase positiva es la segunda del modelo; el resto del test cuenta como negativo
                fpr, tpr, _ = roc_curve(y_test == modelo.classes_[1], y_prob[:, 1])
                fig.add_trace(_curva(fpr, tpr, nombre, i))
            except Exception as e:
                log_audit(
                    usuario=usuario,
                    accion="WARNING_ROC_MODELO",
                    entidad="visualizador",
                    id_entidad=nombre,
                    detalles=f"No se pudo generar curva ROC para el modelo {nombre}: {str(e)}",
                    id_sesion=id_sesion
                )

        fig.add_trace(referencia([0, 1], [0, 1], "Aleatorio (AUC = 0.5)"))
        return _con_ejes_roc(fig, titulo or "Comparación de Modelos - Curva ROC")
    except Exception as e:
        log_audit(
            usuario=usuario,
            accion="ERROR_COMPARAR_MODELOS_ROC",
            entidad="visualizador",
            id_entidad="N/A",
            detalles=f"Error al comparar modelos con curvas ROC: {str(e)}",
            id_sesion=id_sesion
        )
        return figura_de_error(f"Error al comparar modelos con curvas ROC:\n{str(e)}")
