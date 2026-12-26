"""
Gráficos de evaluación de clasificación: matriz de confusión, curvas ROC y precisión-recall.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    auc,
    RocCurveDisplay,
    PrecisionRecallDisplay,
    ConfusionMatrixDisplay,
)
from typing import Dict, List, Optional, Any, Literal
from src.audit.logger import log_audit
from src.modelos.evaluador import posiciones_con_curva
from src.modelos.estilo_graficos import PALETA_COLORES, ESTILO_PLOT, configurar_estilo_plots

def generar_matriz_confusion(
    y_true: np.ndarray, 
    y_pred: np.ndarray, 
    id_sesion: str,
    usuario: str,
    clases: Optional[List[str]] = None,
    normalizar: Optional[Literal['true', 'pred', 'all']] = None,
    titulo: Optional[str] = None,
    etiquetas: Optional[List] = None,
) -> Figure:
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
        plt.Figure: Figura con la matriz de confusión
    """
    try:
        configurar_estilo_plots()

        # Crear matriz de confusión
        cm = confusion_matrix(y_true, y_pred, labels=etiquetas, normalize=normalizar)

        # Crear figura
        fig, ax = plt.subplots(figsize=ESTILO_PLOT["figsize"])

        # Generar visualización. La barra de color se agrega abajo, una sola vez y con su etiqueta
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=clases)
        disp.plot(cmap='Blues', ax=ax, colorbar=False)

        # Personalizar gráfico
        ax.set_title(titulo or "Matriz de Confusión")
        ax.grid(False)

        fig.colorbar(disp.im_, ax=ax, label="Proporción" if normalizar else "Conteo")
        
        # Ajustar diseño
        fig.tight_layout()
        
        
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
        # Crear figura de error
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(0.5, 0.5, f"Error al generar matriz de confusión:\n{str(e)}",
                ha='center', va='center', fontsize=12, color='red')
        ax.axis('off')
        return fig


def generar_curva_roc(
    y_true: np.ndarray, 
    y_prob: np.ndarray, 
    id_sesion: str,
    usuario: str,
    etiquetas: List,
    clases: Optional[List[str]] = None,
    titulo: Optional[str] = None
) -> Figure:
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
        plt.Figure: en binario, la curva de la segunda clase; en multiclase, una por cada
        clase que se puede trazar (contra el resto)
    """
    try:
        configurar_estilo_plots()
        fig, ax = plt.subplots(figsize=ESTILO_PLOT["figsize"])
        nombres = clases or [str(e) for e in etiquetas]

        for i in posiciones_con_curva(y_true, etiquetas):
            fpr, tpr, _ = roc_curve(y_true == etiquetas[i], y_prob[:, i])
            roc_auc = auc(fpr, tpr)
            if len(etiquetas) == 2:
                RocCurveDisplay(fpr=fpr, tpr=tpr, roc_auc=roc_auc).plot(ax=ax, color=PALETA_COLORES["principal"])
            else:
                ax.plot(fpr, tpr, label=f'{nombres[i]} (AUC = {roc_auc:.3f})')

        # Línea de referencia (clasificador aleatorio)
        ax.plot([0, 1], [0, 1], color=PALETA_COLORES["gris"], linestyle='--', label='Aleatorio (AUC = 0.5)')

        # Personalizar gráfico
        ax.set_xlabel('Tasa de Falsos Positivos')
        ax.set_ylabel('Tasa de Verdaderos Positivos')
        ax.set_title(titulo or "Curva ROC")
        ax.legend(loc="lower right")
        ax.grid(ESTILO_PLOT["grid"])
        
        # Ajustar diseño
        fig.tight_layout()
        
        
        return fig
    except Exception as e:
        log_audit(
            usuario=usuario,
            accion="ERROR_CURVA_ROC",
            entidad="visualizador",
            id_entidad="N/A",
            detalles=f"Error al generar curva ROC: {str(e)}",
            id_sesion=id_sesion
        )
        # Crear figura de error
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(0.5, 0.5, f"Error al generar curva ROC:\n{str(e)}",
                ha='center', va='center', fontsize=12, color='red')
        ax.axis('off')
        return fig


def generar_curva_precision_recall(
    y_true: np.ndarray, 
    y_prob: np.ndarray, 
    id_sesion: str,
    usuario: str,
    etiquetas: List,
    clases: Optional[List[str]] = None,
    titulo: Optional[str] = None
) -> Figure:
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
        plt.Figure: en binario, la curva de la segunda clase; en multiclase, una por cada
        clase que se puede trazar (contra el resto)
    """
    try:
        configurar_estilo_plots()
        fig, ax = plt.subplots(figsize=ESTILO_PLOT["figsize"])
        nombres = clases or [str(e) for e in etiquetas]

        for i in posiciones_con_curva(y_true, etiquetas):
            precision, recall, _ = precision_recall_curve(y_true == etiquetas[i], y_prob[:, i])
            pr_auc = auc(recall, precision)
            if len(etiquetas) == 2:
                PrecisionRecallDisplay(precision=precision, recall=recall, average_precision=pr_auc).plot(
                    ax=ax, color=PALETA_COLORES["principal"]
                )
            else:
                ax.plot(recall, precision, label=f'{nombres[i]} (AUC = {pr_auc:.3f})')

        if len(etiquetas) > 2:
            ax.set_xlabel('Recall')
            ax.set_ylabel('Precision')
            ax.legend(loc="lower left")
        
        # Personalizar gráfico
        ax.set_title(titulo or "Curva Precision-Recall")
        ax.grid(ESTILO_PLOT["grid"])
        
        # Ajustar diseño
        fig.tight_layout()
        
        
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
        # Crear figura de error
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(0.5, 0.5, f"Error al generar curva Precision-Recall:\n{str(e)}",
                ha='center', va='center', fontsize=12, color='red')
        ax.axis('off')
        return fig


def comparar_modelos_roc(
    modelos: Dict[str, Dict[str, Any]],
    X_test: np.ndarray,
    y_test: np.ndarray,
    id_sesion: str,
    usuario: str,
    titulo: Optional[str] = None
) -> Figure:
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
        plt.Figure: Figura con la comparación de curvas ROC
    """
    try:
        configurar_estilo_plots()
        
        # Crear figura
        fig, ax = plt.subplots(figsize=ESTILO_PLOT["figsize"])
        
        # Graficar línea de referencia (clasificador aleatorio)
        ax.plot([0, 1], [0, 1], color=PALETA_COLORES["gris"], linestyle='--', label='Aleatorio (AUC = 0.5)')
        
        # Colores para los diferentes modelos
        colores = list(PALETA_COLORES.values())
        
        # Graficar curva ROC para cada modelo
        for i, (nombre, modelo_info) in enumerate(modelos.items()):
            modelo = modelo_info.get("modelo")
            if not modelo:
                continue
                
            # Obtener probabilidades predichas
            try:
                y_prob = modelo.predict_proba(X_test)
                
                # La clase positiva es la segunda del modelo; el resto del test cuenta como negativo
                fpr, tpr, _ = roc_curve(y_test == modelo.classes_[1], y_prob[:, 1])
                roc_auc = auc(fpr, tpr)
                
                # Usar colores cíclicos
                color_idx = i % len(colores)
                color = colores[color_idx]
                
                ax.plot(fpr, tpr, label=f'{nombre} (AUC = {roc_auc:.3f})', color=color)
            except Exception as e:
                log_audit(
                    usuario=usuario,
                    accion="WARNING_ROC_MODELO",
                    entidad="visualizador",
                    id_entidad=nombre,
                    detalles=f"No se pudo generar curva ROC para el modelo {nombre}: {str(e)}",
                    id_sesion=id_sesion
                )
        
        # Personalizar gráfico
        ax.set_xlabel('Tasa de Falsos Positivos')
        ax.set_ylabel('Tasa de Verdaderos Positivos')
        ax.set_title(titulo or "Comparación de Modelos - Curva ROC")
        ax.legend(loc="lower right")
        ax.grid(ESTILO_PLOT["grid"])
        
        # Ajustar diseño
        fig.tight_layout()
        
        
        return fig
    except Exception as e:
        log_audit(
            usuario=usuario,
            accion="ERROR_COMPARAR_MODELOS_ROC",
            entidad="visualizador",
            id_entidad="N/A",
            detalles=f"Error al comparar modelos con curvas ROC: {str(e)}",
            id_sesion=id_sesion
        )
        # Crear figura de error
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(0.5, 0.5, f"Error al comparar modelos con curvas ROC:\n{str(e)}",
                ha='center', va='center', fontsize=12, color='red')
        ax.axis('off')
        return fig
