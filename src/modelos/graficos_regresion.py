"""
Gráficos de evaluación de regresión: residuos y comparación de distribuciones.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import seaborn as sns
from typing import Optional
from src.audit.logger import log_audit
from src.modelos.estilo_graficos import PALETA_COLORES, ESTILO_PLOT, configurar_estilo_plots

def generar_grafico_residuos(
    y_true: np.ndarray, 
    y_pred: np.ndarray, 
    id_sesion: str,
    usuario: str,
    titulo: Optional[str] = None
) -> Figure:
    """
    Genera un gráfico de residuos para un modelo de regresión.
    
    Args:
        y_true: Valores reales
        y_pred: Valores predichos por el modelo
        id_sesion (str): ID de la sesión actual para trazabilidad
        usuario (str): Usuario que ejecuta la operación
        titulo: Título del gráfico
        
    Returns:
        plt.Figure: Figura con el gráfico de residuos
    """
    try:
        configurar_estilo_plots()
        
        # Calcular residuos
        residuos = y_true - y_pred
        
        # Crear figura con subplots
        fig, axs = plt.subplots(2, 2, figsize=(12, 10))
        
        # 1. Residuos vs. Valores predichos
        axs[0, 0].scatter(y_pred, residuos, alpha=0.6, color=PALETA_COLORES["principal"])
        axs[0, 0].axhline(y=0, color=PALETA_COLORES["terciario"], linestyle="--")
        axs[0, 0].set_xlabel("Valores predichos")
        axs[0, 0].set_ylabel("Residuos")
        axs[0, 0].set_title("Residuos vs. Predicciones")
        axs[0, 0].grid(ESTILO_PLOT["grid"])
        
        # 2. Histograma de residuos
        axs[0, 1].hist(residuos, bins=30, alpha=0.7, color=PALETA_COLORES["principal"])
        axs[0, 1].axvline(x=0, color=PALETA_COLORES["terciario"], linestyle="--")
        axs[0, 1].set_xlabel("Residuos")
        axs[0, 1].set_ylabel("Frecuencia")
        axs[0, 1].set_title("Distribución de Residuos")
        axs[0, 1].grid(ESTILO_PLOT["grid"])
        
        # 3. QQ-plot de residuos
        import scipy.stats as stats
        stats.probplot(residuos, plot=axs[1, 0])
        axs[1, 0].set_title("Q-Q Plot de Residuos")
        axs[1, 0].grid(ESTILO_PLOT["grid"])
        
        # 4. Predicciones vs. Valores reales
        axs[1, 1].scatter(y_true, y_pred, alpha=0.6, color=PALETA_COLORES["secundario"])
        
        # Añadir línea de referencia (predicción perfecta)
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        axs[1, 1].plot([min_val, max_val], [min_val, max_val], color=PALETA_COLORES["terciario"], linestyle="--")
        
        axs[1, 1].set_xlabel("Valores reales")
        axs[1, 1].set_ylabel("Valores predichos")
        axs[1, 1].set_title("Predicciones vs. Valores reales")
        axs[1, 1].grid(ESTILO_PLOT["grid"])
        
        # Título global
        fig.suptitle(titulo or "Análisis de Residuos", fontsize=16)
          # Ajustar diseño
        fig.tight_layout(rect=(0, 0, 1, 0.96))  # Dejar espacio para el título
        
        log_audit(
            usuario=usuario,
            accion="GRAFICO_RESIDUOS_OK",
            entidad="visualizador",
            id_entidad="N/A",
            detalles="Gráfico de residuos generado correctamente",
            id_sesion=id_sesion
        )
        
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
        # Crear figura de error
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(0.5, 0.5, f"Error al generar gráfico de residuos:\n{str(e)}",
                ha='center', va='center', fontsize=12, color='red')
        ax.axis('off')
        return fig


def comparar_distribuciones(
    y_true: np.ndarray, 
    y_pred: np.ndarray, 
    id_sesion: str,
    usuario: str,
    titulo: Optional[str] = None
) -> Figure:
    """
    Compara las distribuciones de valores reales y predichos para un modelo de regresión.
    
    Args:
        y_true: Valores reales
        y_pred: Valores predichos por el modelo
        id_sesion (str): ID de la sesión actual para trazabilidad
        usuario (str): Usuario que ejecuta la operación
        titulo: Título del gráfico
        
    Returns:
        plt.Figure: Figura con la comparación de distribuciones
    """
    try:
        configurar_estilo_plots()
        
        # Crear figura
        fig, axs = plt.subplots(1, 2, figsize=(14, 6))
        
        # 1. Histogramas superpuestos
        axs[0].hist(y_true, bins=30, alpha=0.7, label="Valores reales", color=PALETA_COLORES["principal"])
        axs[0].hist(y_pred, bins=30, alpha=0.7, label="Predicciones", color=PALETA_COLORES["secundario"])
        axs[0].set_xlabel("Valores")
        axs[0].set_ylabel("Frecuencia")
        axs[0].set_title("Histograma de distribuciones")
        axs[0].legend()
        axs[0].grid(ESTILO_PLOT["grid"])
        
        # 2. Densidad KDE
        sns.kdeplot(y_true, ax=axs[1], label="Valores reales", color=PALETA_COLORES["principal"])
        sns.kdeplot(y_pred, ax=axs[1], label="Predicciones", color=PALETA_COLORES["secundario"])
        axs[1].set_xlabel("Valores")
        axs[1].set_ylabel("Densidad")
        axs[1].set_title("Estimación de densidad")
        axs[1].legend()
        axs[1].grid(ESTILO_PLOT["grid"])
        
        # Título global
        fig.suptitle(titulo or "Comparación de Distribuciones", fontsize=16)
          # Ajustar diseño
        fig.tight_layout(rect=(0, 0, 1, 0.94))  # Dejar espacio para el título
        
        log_audit(
            usuario=usuario,
            accion="COMPARAR_DISTRIBUCIONES_OK",
            entidad="visualizador",
            id_entidad="N/A",
            detalles="Comparación de distribuciones generada correctamente",
            id_sesion=id_sesion
        )
        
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
        # Crear figura de error
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(0.5, 0.5, f"Error al comparar distribuciones:\n{str(e)}",
                ha='center', va='center', fontsize=12, color='red')
        ax.axis('off')
        return fig
