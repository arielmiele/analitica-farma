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
from src.modelos.estilo_graficos import PALETA_COLORES, ESTILO_PLOT, configurar_estilo_plots

def generar_matriz_confusion(
    y_true: np.ndarray, 
    y_pred: np.ndarray, 
    id_sesion: str,
    usuario: str,
    clases: Optional[List[str]] = None,
    normalizar: Optional[Literal['true', 'pred', 'all']] = None,
    titulo: Optional[str] = None
) -> Figure:
    """
    Genera una matriz de confusión para un modelo de clasificación.
    
    Args:
        y_true: Valores reales de las clases
        y_pred: Valores predichos por el modelo
        id_sesion (str): ID de la sesión actual para trazabilidad
        usuario (str): Usuario que ejecuta la operación
        clases: Lista de nombres de las clases (opcional)
        normalizar: Tipo de normalización ('true', 'pred', 'all' o None)
        titulo: Título del gráfico
        
    Returns:
        plt.Figure: Figura con la matriz de confusión
    """
    try:
        configurar_estilo_plots()
        
        # Crear matriz de confusión
        cm = confusion_matrix(y_true, y_pred, normalize=normalizar)
        
        # Crear figura
        fig, ax = plt.subplots(figsize=ESTILO_PLOT["figsize"])
        
        # Generar visualización
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=clases)
        disp.plot(cmap='Blues', ax=ax, colorbar=True)
        
        # Personalizar gráfico
        ax.set_title(titulo or "Matriz de Confusión")
        plt.grid(False)
        
        if normalizar:
            plt.colorbar(disp.im_, ax=ax, label="Proporción")
        else:
            plt.colorbar(disp.im_, ax=ax, label="Conteo")
        
        # Ajustar diseño
        fig.tight_layout()
        
        log_audit(
            usuario=usuario,
            accion="MATRIZ_CONFUSION_OK",
            entidad="visualizador",
            id_entidad="N/A",
            detalles="Matriz de confusión generada correctamente",
            id_sesion=id_sesion
        )
        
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
    clases: Optional[List[str]] = None,
    multi_clase: bool = False,
    titulo: Optional[str] = None
) -> Figure:
    """
    Genera una curva ROC para un modelo de clasificación.
    
    Args:
        y_true: Valores reales de las clases
        y_prob: Probabilidades predichas por el modelo
        id_sesion (str): ID de la sesión actual para trazabilidad
        usuario (str): Usuario que ejecuta la operación
        clases: Lista de nombres de las clases (opcional)
        multi_clase: Si es True, genera curvas ROC para cada clase en problemas multiclase
        titulo: Título del gráfico
        
    Returns:
        plt.Figure: Figura con la curva ROC
    """
    try:
        configurar_estilo_plots()
        fig, ax = plt.subplots(figsize=ESTILO_PLOT["figsize"])
        
        # Caso binario
        if not multi_clase:
            # Para problemas binarios, y_prob puede ser una matriz de [n_samples, 2]
            # o un vector de [n_samples] con la probabilidad de la clase positiva
            if len(y_prob.shape) > 1 and y_prob.shape[1] > 1:
                y_prob = y_prob[:, 1]
                
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            roc_auc = auc(fpr, tpr)
            
            # Graficar curva ROC
            RocCurveDisplay(fpr=fpr, tpr=tpr, roc_auc=roc_auc).plot(ax=ax, color=PALETA_COLORES["principal"])
            
            # Graficar línea de referencia (clasificador aleatorio)
            ax.plot([0, 1], [0, 1], color=PALETA_COLORES["gris"], linestyle='--', label='Aleatorio (AUC = 0.5)')
            
        # Caso multiclase
        else:
            # Si no tenemos nombres de clases, usamos índices
            if clases is None:
                if len(y_prob.shape) > 1:
                    n_clases = y_prob.shape[1]
                else:
                    n_clases = len(np.unique(y_true))
                clases = [f"Clase {i}" for i in range(n_clases)]            # Para problemas multiclase, hacemos un enfoque más simple
            # Calcular la curva ROC directamente para cada clase individualmente
            if len(np.unique(y_true)) > 2:
                clases_unicas = np.unique(y_true)
                
                for i, clase in enumerate(clases_unicas):
                    try:
                        # Crear etiquetas binarias para esta clase (1 si es la clase, 0 en caso contrario)
                        y_true_bin = np.where(y_true == clase, 1, 0)
                        
                        # Si y_prob es una matriz de probabilidades para cada clase
                        if len(y_prob.shape) > 1 and y_prob.shape[1] > 1:
                            y_prob_clase = y_prob[:, i]
                        else:
                            # Si solo tenemos una columna, no podemos hacer multiclase
                            log_audit(
                                usuario=usuario,
                                accion="WARNING_ROC_MULTICLASE",
                                entidad="visualizador",
                                id_entidad="N/A",
                                detalles="No se pueden generar curvas ROC multiclase con una sola columna de probabilidades",
                                id_sesion=id_sesion
                            )
                            break
                            
                        # Calcular curva ROC
                        fpr, tpr, _ = roc_curve(y_true_bin, y_prob_clase)
                        roc_auc = auc(fpr, tpr)
                        
                        # Nombre de la clase (usar el proporcionado si existe)
                        nombre_clase = clases[i] if clases and i < len(clases) else f"Clase {clase}"
                        ax.plot(fpr, tpr, label=f'{nombre_clase} (AUC = {roc_auc:.3f})')
                    except Exception as e:
                        log_audit(
                            usuario=usuario,
                            accion="WARNING_ROC_CLASE",
                            entidad="visualizador",
                            id_entidad="N/A",
                            detalles=f"Error al calcular curva ROC para clase {clase}: {str(e)}",
                            id_sesion=id_sesion
                        )
                        continue
                    roc_auc = auc(fpr, tpr)
                    ax.plot(fpr, tpr, label=f'{clase} (AUC = {roc_auc:.3f})')
            
            # Graficar línea de referencia
            ax.plot([0, 1], [0, 1], color=PALETA_COLORES["gris"], linestyle='--', label='Aleatorio (AUC = 0.5)')
        
        # Personalizar gráfico
        ax.set_xlabel('Tasa de Falsos Positivos')
        ax.set_ylabel('Tasa de Verdaderos Positivos')
        ax.set_title(titulo or "Curva ROC")
        ax.legend(loc="lower right")
        ax.grid(ESTILO_PLOT["grid"])
        
        # Ajustar diseño
        fig.tight_layout()
        
        log_audit(
            usuario=usuario,
            accion="CURVA_ROC_OK",
            entidad="visualizador",
            id_entidad="N/A",
            detalles="Curva ROC generada correctamente",
            id_sesion=id_sesion
        )
        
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
    clases: Optional[List[str]] = None,
    multi_clase: bool = False,
    titulo: Optional[str] = None
) -> Figure:
    """
    Genera una curva Precision-Recall para un modelo de clasificación.
    
    Args:
        y_true: Valores reales de las clases
        y_prob: Probabilidades predichas por el modelo
        id_sesion (str): ID de la sesión actual para trazabilidad
        usuario (str): Usuario que ejecuta la operación
        clases: Lista de nombres de las clases (opcional)
        multi_clase: Si es True, genera curvas PR para cada clase en problemas multiclase
        titulo: Título del gráfico
        
    Returns:
        plt.Figure: Figura con la curva Precision-Recall
    """
    try:
        configurar_estilo_plots()
        fig, ax = plt.subplots(figsize=ESTILO_PLOT["figsize"])
        
        # Caso binario
        if not multi_clase:
            # Para problemas binarios, y_prob puede ser una matriz de [n_samples, 2]
            # o un vector de [n_samples] con la probabilidad de la clase positiva
            if len(y_prob.shape) > 1 and y_prob.shape[1] > 1:
                y_prob = y_prob[:, 1]
                
            precision, recall, _ = precision_recall_curve(y_true, y_prob)
            pr_auc = auc(recall, precision)
            
            # Graficar curva PR
            PrecisionRecallDisplay(precision=precision, recall=recall, average_precision=pr_auc).plot(
                ax=ax, color=PALETA_COLORES["principal"]
            )
            
        # Caso multiclase
        else:
            # Si no tenemos nombres de clases, usamos índices
            if clases is None:
                if len(y_prob.shape) > 1:
                    n_clases = y_prob.shape[1]
                else:
                    n_clases = len(np.unique(y_true))
                clases = [f"Clase {i}" for i in range(n_clases)]            # Para problemas multiclase, hacemos un enfoque más simple
            # Calcular la curva PR directamente para cada clase individualmente
            if len(np.unique(y_true)) > 2:
                clases_unicas = np.unique(y_true)
                
                for i, clase in enumerate(clases_unicas):
                    try:
                        # Crear etiquetas binarias para esta clase (1 si es la clase, 0 en caso contrario)
                        y_true_bin = np.where(y_true == clase, 1, 0)
                        
                        # Si y_prob es una matriz de probabilidades para cada clase
                        if len(y_prob.shape) > 1 and y_prob.shape[1] > 1:
                            y_prob_clase = y_prob[:, i]
                        else:
                            # Si solo tenemos una columna, no podemos hacer multiclase
                            log_audit(
                                usuario=usuario,
                                accion="WARNING_PR_MULTICLASE",
                                entidad="visualizador",
                                id_entidad="N/A",
                                detalles="No se pueden generar curvas PR multiclase con una sola columna de probabilidades",
                                id_sesion=id_sesion
                            )
                            break
                            
                        # Calcular curva PR
                        precision, recall, _ = precision_recall_curve(y_true_bin, y_prob_clase)
                        pr_auc = auc(recall, precision)
                        
                        # Nombre de la clase (usar el proporcionado si existe)
                        nombre_clase = clases[i] if clases and i < len(clases) else f"Clase {clase}"
                        ax.plot(recall, precision, label=f'{nombre_clase} (AUC = {pr_auc:.3f})')
                    except Exception as e:
                        log_audit(
                            usuario=usuario,
                            accion="WARNING_PR_CLASE",
                            entidad="visualizador",
                            id_entidad="N/A",
                            detalles=f"Error al calcular curva PR para clase {clase}: {str(e)}",
                            id_sesion=id_sesion
                        )
                        continue
                    pr_auc = auc(recall, precision)
                    ax.plot(recall, precision, label=f'{clase} (AUC = {pr_auc:.3f})')
            
            ax.set_xlabel('Recall')
            ax.set_ylabel('Precision')
            ax.legend(loc="lower left")
        
        # Personalizar gráfico
        ax.set_title(titulo or "Curva Precision-Recall")
        ax.grid(ESTILO_PLOT["grid"])
        
        # Ajustar diseño
        fig.tight_layout()
        
        log_audit(
            usuario=usuario,
            accion="CURVA_PR_OK",
            entidad="visualizador",
            id_entidad="N/A",
            detalles="Curva Precision-Recall generada correctamente",
            id_sesion=id_sesion
        )
        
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
    Compara múltiples modelos de clasificación mediante curvas ROC.
    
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
                
                # Para problemas binarios, tomamos la probabilidad de la clase positiva
                if y_prob.shape[1] == 2:
                    y_prob = y_prob[:, 1]
                    
                fpr, tpr, _ = roc_curve(y_test, y_prob)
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
        
        log_audit(
            usuario=usuario,
            accion="COMPARAR_MODELOS_ROC_OK",
            entidad="visualizador",
            id_entidad="N/A",
            detalles="Comparación de modelos ROC generada correctamente",
            id_sesion=id_sesion
        )
        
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
