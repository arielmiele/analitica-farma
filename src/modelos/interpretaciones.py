"""
Textos que explican en palabras los resultados de cada gráfico. No dibuja nada.

Son cortos a propósito: unas frases con los números propios del modelo y, si corresponde,
algo que se pueda hacer en la aplicación.
"""
import numpy as np
import pandas as pd
from scipy import stats
from typing import List, Optional


def metricas_por_clase(matriz: np.ndarray, clases: List[str]) -> pd.DataFrame:
    """
    Args:
        matriz: Matriz de confusión de conteos (filas: clase real). No sirve la normalizada

    Returns:
        pd.DataFrame: por clase, sus casos reales, precisión y recall (0 si no se pueden calcular)
    """
    aciertos = np.diag(matriz).astype(float)
    reales = matriz.sum(axis=1)
    predichos = matriz.sum(axis=0)
    return pd.DataFrame({
        "Clase": list(clases),
        "Casos": reales.astype(int),
        "Precisión": np.divide(aciertos, predichos, out=np.zeros_like(aciertos), where=predichos > 0),
        "Recall": np.divide(aciertos, reales, out=np.zeros_like(aciertos), where=reales > 0),
    })


def generar_interpretacion_matriz_confusion(
    matriz: np.ndarray,
    clases: Optional[List[str]] = None
) -> str:
    """
    Resume la matriz de confusión: aciertos, la clase que más cuesta y el error más frecuente.

    Args:
        matriz: Matriz de confusión de conteos. No sirve la normalizada: el texto habla de casos
        clases: Nombres de las clases

    Returns:
        str: Interpretación en pocas frases
    """
    if clases is None:
        clases = [f"Clase {i}" for i in range(matriz.shape[0])]

    aciertos, total = int(np.trace(matriz)), int(matriz.sum())
    texto = f"Acierta **{aciertos} de {total}** casos ({aciertos / total:.2f})."

    errores = matriz.copy()
    np.fill_diagonal(errores, 0)
    if errores.sum() == 0:
        return texto + " No confunde ninguna clase; conviene comprobarlo en «Validación cruzada»."

    tabla = metricas_por_clase(matriz, clases)
    con_casos = tabla[tabla["Casos"] > 0]
    peor = con_casos.loc[con_casos["Recall"].idxmin()]
    reconocidos = int(round(peor["Recall"] * peor["Casos"]))
    texto += (
        f" La clase que más le cuesta es **{peor['Clase']}**: reconoce {reconocidos} de {peor['Casos']} "
        f"(recall {peor['Recall']:.2f})."
    )
    real, predicha = np.unravel_index(np.argmax(errores), errores.shape)
    texto += (
        f" El error más frecuente es **{clases[real]}** predicho como **{clases[predicha]}** "
        f"({int(errores[real, predicha])})."
    )
    return texto + (
        "\n\nSi no reconocer una clase es lo más costoso, conviene usar el criterio "
        "«Balanced accuracy» en «Recomendar modelo»."
    )


def generar_interpretacion_curva_roc(auc_valor: float) -> str:
    """
    Args:
        auc_valor: Valor del área bajo la curva ROC

    Returns:
        str: Interpretación en pocas frases
    """
    if auc_valor >= 0.9:
        calificacion = "excelente"
        accion = "Un valor tan alto conviene comprobarlo en «Validación cruzada», para descartar sobreajuste."
    elif auc_valor >= 0.8:
        calificacion = "buena"
        accion = "En «Comparar Modelos» se ve si otro modelo separa mejor."
    elif auc_valor >= 0.7:
        calificacion = "aceptable"
        accion = "En «Comparar Modelos» se ve si otro modelo separa mejor."
    else:
        calificacion = "débil" if auc_valor >= 0.6 else "deficiente"
        accion = "Conviene revisar las predictoras en «Configurar datos» y volver a entrenar."

    return (
        f"El área bajo la curva (AUC) es **{auc_valor:.3f}**: separación **{calificacion}** entre las clases "
        f"(0,5 equivale al azar y 1 es perfecta).\n\n{accion}"
    )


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
    Args:
        residuos: Array de residuos (y_true - y_pred)
        predicciones: Array de y_pred, en el mismo orden

    Returns:
        str: Sesgo, variabilidad, forma (solo si no es normal) y qué hacer, en pocas frases
    """
    media = np.mean(residuos)
    desv_est = np.std(residuos)
    _, p_normal = stats.normaltest(residuos)
    p_varianza = _p_de_varianza_constante(np.asarray(residuos), np.asarray(predicciones))
    heterocedastico = p_varianza is not None and p_varianza < 0.05
    sesgado = abs(media) >= 0.1 * desv_est

    if not sesgado:
        frases = [f"Los errores se reparten alrededor de cero (media {media:.3g}, desviación {desv_est:.3g})."]
    else:
        sentido = "subestimar" if media > 0 else "sobrestimar"
        frases = [f"El modelo tiende a **{sentido}**: la media del error es {media:.3g} (desviación {desv_est:.3g})."]

    if p_varianza is None:
        frases.append("Hay muy pocos datos de prueba para saber si la varianza es constante.")
    elif heterocedastico:
        frases.append(
            f"Hay **evidencia de heterocedasticidad** (Levene, p = {p_varianza:.4f}): "
            "el tamaño del error cambia según el valor predicho."
        )
    else:
        frases.append(f"**No hay evidencia de heterocedasticidad** (Levene, p = {p_varianza:.4f}).")

    if p_normal <= 0.05:
        frases.append("Su distribución no es normal, posible señal de valores atípicos.")

    if sesgado or heterocedastico or p_normal <= 0.05:
        frases.append(
            "\n\nConviene revisar los datos en «Analizar calidad», probar otras predictoras o comparar "
            "con otros modelos."
        )
    return " ".join(frases)
