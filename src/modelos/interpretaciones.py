"""
Textos que explican en palabras los resultados de cada gráfico. No dibuja nada.
"""
import numpy as np
from scipy import stats
from typing import List, Optional

def generar_interpretacion_matriz_confusion(
    matriz: np.ndarray, 
    clases: Optional[List[str]] = None
) -> str:
    """
    Genera una interpretación textual de la matriz de confusión.
    
    Args:
        matriz: Matriz de confusión de conteos. No sirve la normalizada: las métricas del texto
            (verdaderos positivos, precisión, recall) se calculan sobre cantidades de casos
        clases: Nombres de las clases
        
    Returns:
        str: Interpretación textual de la matriz
    """
    if clases is None:
        clases = [f"Clase {i}" for i in range(matriz.shape[0])]
    
    # Calcular métricas básicas
    n_clases = matriz.shape[0]
    diagonal = np.diag(matriz)
    
    # Iniciar texto
    texto = "### Interpretación de la Matriz de Confusión\n\n"
    
    # Analizar cada clase
    for i in range(n_clases):
        clase = clases[i]
        verdaderos_positivos = diagonal[i]
        falsos_positivos = np.sum(matriz[:, i]) - verdaderos_positivos
        falsos_negativos = np.sum(matriz[i, :]) - verdaderos_positivos
        
        precision = verdaderos_positivos / (verdaderos_positivos + falsos_positivos) if (verdaderos_positivos + falsos_positivos) > 0 else 0
        recall = verdaderos_positivos / (verdaderos_positivos + falsos_negativos) if (verdaderos_positivos + falsos_negativos) > 0 else 0
        
        texto += f"**{clase}**:\n"
        texto += f"- Verdaderos Positivos: {verdaderos_positivos:.0f}\n"
        texto += f"- Falsos Positivos: {falsos_positivos:.0f}\n"
        texto += f"- Falsos Negativos: {falsos_negativos:.0f}\n"
        texto += f"- Precisión: {precision:.2f}\n"
        texto += f"- Recall: {recall:.2f}\n\n"
    
    # Exactitud global
    exactitud = np.sum(diagonal) / np.sum(matriz)
    texto += f"**Exactitud Global**: {exactitud:.2f}\n\n"
    
    # Interpretación general
    texto += "**Análisis General**:\n"
    
    # Identificar clases con mejor y peor desempeño
    precisions = []
    recalls = []
    
    for i in range(n_clases):
        vp = diagonal[i]
        fp = np.sum(matriz[:, i]) - vp
        fn = np.sum(matriz[i, :]) - vp
        
        prec = vp / (vp + fp) if (vp + fp) > 0 else 0
        rec = vp / (vp + fn) if (vp + fn) > 0 else 0
        
        precisions.append(prec)
        recalls.append(rec)
    
    mejor_precision_idx = np.argmax(precisions)
    peor_precision_idx = np.argmin(precisions)
    mejor_recall_idx = np.argmax(recalls)
    peor_recall_idx = np.argmin(recalls)
    
    texto += f"- Mejor precisión: {clases[mejor_precision_idx]} ({precisions[mejor_precision_idx]:.2f})\n"
    texto += f"- Peor precisión: {clases[peor_precision_idx]} ({precisions[peor_precision_idx]:.2f})\n"
    texto += f"- Mejor recall: {clases[mejor_recall_idx]} ({recalls[mejor_recall_idx]:.2f})\n"
    texto += f"- Peor recall: {clases[peor_recall_idx]} ({recalls[peor_recall_idx]:.2f})\n\n"
    
    # Confusiones más comunes
    confusiones = []
    for i in range(n_clases):
        for j in range(n_clases):
            if i != j:
                confusiones.append((i, j, matriz[i, j]))
    
    # Ordenar por valor de confusión (descendente)
    confusiones.sort(key=lambda x: x[2], reverse=True)
    
    if confusiones:
        texto += "**Confusiones más comunes**:\n"
        for i in range(min(3, len(confusiones))):
            clase_real, clase_pred, valor = confusiones[i]
            texto += f"- {clases[clase_real]} confundido con {clases[clase_pred]}: {valor:.0f} veces\n"
    
    return texto


def generar_interpretacion_curva_roc(auc_valor: float) -> str:
    """
    Genera una interpretación textual del valor AUC de la curva ROC.
    
    Args:
        auc_valor: Valor del área bajo la curva ROC
        
    Returns:
        str: Interpretación textual del AUC
    """
    texto = "### Interpretación de la Curva ROC\n\n"
    texto += f"El área bajo la curva ROC (AUC) es **{auc_valor:.3f}**.\n\n"
    
    # Interpretación según el valor de AUC
    if auc_valor >= 0.9:
        texto += "Este valor indica un **excelente** poder discriminativo del modelo. Tiene una alta capacidad para distinguir entre las clases positiva y negativa.\n\n"
    elif auc_valor >= 0.8:
        texto += "Este valor indica un **buen** poder discriminativo del modelo. Distingue bien entre las clases positiva y negativa en la mayoría de los casos.\n\n"
    elif auc_valor >= 0.7:
        texto += "Este valor indica un poder discriminativo **aceptable** del modelo. Puede distinguir entre las clases positiva y negativa, pero comete algunos errores.\n\n"
    elif auc_valor >= 0.6:
        texto += "Este valor indica un poder discriminativo **débil** del modelo. Tiene dificultades para distinguir entre las clases positiva y negativa.\n\n"
    else:
        texto += "Este valor indica un poder discriminativo **deficiente** del modelo. Su capacidad de predicción es apenas mejor que un clasificador aleatorio.\n\n"
    
    texto += "**Recordatorio**: Un AUC de 0.5 equivale a un clasificador aleatorio, mientras que un AUC de 1.0 representa un clasificador perfecto.\n\n"
    
    # Recomendaciones basadas en el AUC
    texto += "**Recomendaciones**:\n"
    
    if auc_valor < 0.7:
        texto += "- Considere utilizar técnicas de selección de características para mejorar el rendimiento.\n"
        texto += "- Pruebe con diferentes algoritmos de clasificación que puedan adaptarse mejor a sus datos.\n"
        texto += "- Evalúe si hay desequilibrio en las clases y aplique técnicas de muestreo si es necesario.\n"
    elif auc_valor < 0.8:
        texto += "- El modelo tiene un rendimiento aceptable, pero podría mejorar con ajuste de hiperparámetros.\n"
        texto += "- Considere técnicas de ensamblado para mejorar el rendimiento.\n"
    else:
        texto += "- El modelo tiene un buen rendimiento, pero verifique que no haya sobreajuste.\n"
        texto += "- Compare con otros modelos para confirmar que es la mejor opción para sus datos.\n"
    
    return texto


def _p_de_varianza_constante(residuos: np.ndarray, predicciones: np.ndarray) -> float | None:
    """
    Test de Levene entre cinco grupos ordenados por el valor predicho; None si hay muy pocos datos.

    Los grupos salen de las predicciones: ordenados por el propio residuo, los de los extremos
    siempre varían distinto y casi cualquier modelo parecía heterocedástico.
    """
    if len(residuos) < 10:
        return None
    ordenados = residuos[np.argsort(predicciones, kind="stable")]
    return float(stats.levene(*np.array_split(ordenados, 5)).pvalue)


def generar_interpretacion_residuos(residuos: np.ndarray, predicciones: np.ndarray) -> str:
    """
    Genera una interpretación textual del análisis de residuos.
    
    Args:
        residuos: Array de residuos (y_true - y_pred)
        predicciones: Array de y_pred, en el mismo orden
        
    Returns:
        str: Interpretación textual de los residuos
    """
    # Calcular estadísticas de los residuos
    media = np.mean(residuos)
    mediana = np.median(residuos)
    desv_est = np.std(residuos)
    min_residuo = np.min(residuos)
    max_residuo = np.max(residuos)
    
    # Evaluar normalidad (aproximadamente)
    _, p_valor = stats.normaltest(residuos)
    
    p_varianza = _p_de_varianza_constante(np.asarray(residuos), np.asarray(predicciones))
    heterocedastico = p_varianza is not None and p_varianza < 0.05
    
    # Construir interpretación
    texto = "### Interpretación del Análisis de Residuos\n\n"
    
    # Estadísticas básicas
    texto += "**Estadísticas de los residuos**:\n"
    texto += f"- Media: {media:.4f}\n"
    texto += f"- Mediana: {mediana:.4f}\n"
    texto += f"- Desviación estándar: {desv_est:.4f}\n"
    texto += f"- Rango: [{min_residuo:.4f}, {max_residuo:.4f}]\n\n"
    
    # Interpretación de media y sesgo
    texto += "**Tendencia central**:\n"
    if abs(media) < 0.1 * desv_est:
        texto += "- Los residuos están **bien centrados** alrededor de cero, lo que indica que el modelo no tiene un sesgo sistemático.\n"
    elif media > 0:
        texto += f"- Los residuos tienen una **media positiva** ({media:.4f}), lo que sugiere que el modelo tiende a **subestimar** los valores reales.\n"
    else:
        texto += f"- Los residuos tienen una **media negativa** ({media:.4f}), lo que sugiere que el modelo tiende a **sobrestimar** los valores reales.\n"
    
    # Normalidad
    texto += "\n**Distribución de residuos**:\n"
    if p_valor > 0.05:
        texto += "- Los residuos siguen aproximadamente una **distribución normal** (p-valor > 0.05), lo que es una buena señal para un modelo de regresión.\n"
    else:
        texto += f"- Los residuos **no siguen una distribución normal** (p-valor = {p_valor:.4f}), lo que podría indicar problemas con el modelo o la presencia de valores atípicos.\n"
    
    # Heterocedasticidad
    texto += "\n**Variabilidad de residuos**:\n"
    if p_varianza is None:
        texto += "- Hay muy pocos datos de prueba para evaluar si la varianza es constante.\n"
    elif heterocedastico:
        texto += f"- Hay **evidencia de heterocedasticidad** (test de Levene, p = {p_varianza:.4f}): la variabilidad de los errores cambia según el valor predicho. Esto puede afectar la fiabilidad de los intervalos de confianza.\n"
    else:
        texto += f"- **No hay evidencia de heterocedasticidad** (test de Levene, p = {p_varianza:.4f}): la variabilidad de los errores es parecida a lo largo de los valores predichos.\n"
    
    # Recomendaciones
    texto += "\n**Recomendaciones**:\n"
    
    if abs(media) > 0.1 * desv_est:
        texto += "- Considere añadir variables predictoras adicionales para reducir el sesgo sistemático.\n"
    
    if p_valor <= 0.05:
        texto += "- Investigue la presencia de valores atípicos y considere su tratamiento.\n"
        texto += "- Explore transformaciones de la variable objetivo (logarítmica, raíz cuadrada, etc.).\n"
    
    if heterocedastico:
        texto += "- Considere aplicar una transformación a la variable objetivo para estabilizar la varianza.\n"
        texto += "- Explore modelos que manejen heterocedasticidad, como regresión ponderada.\n"
    
    if desv_est > (max_residuo - min_residuo) / 4:
        texto += "- El modelo podría beneficiarse de técnicas de regularización para reducir la varianza.\n"
    
    return texto
