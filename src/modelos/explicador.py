"""
Módulo de explicación de modelos usando SHAP.
Todas las funciones aquí son independientes de la UI y cumplen con el patrón Model-View.
"""
import shap
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from src.audit.logger import log_audit
from src.config.ajustes import SEMILLA
from src.modelos.modelo_serializer import nombre_estimador

# SHAP es caro: con más filas que el máximo se explica una muestra, como (máximo, muestra).
# En clasificación el máximo es menor porque se evalúa predict_proba, hasta 9 s cada 100 filas.
FILAS_REGRESION = (2000, 1000)
FILAS_CLASIFICACION = (500, 500)
LOTE_FILAS = 25  # filas por llamada a SHAP; define cada cuánto se informa el avance
FILAS_FONDO = 50  # filas de referencia contra las que SHAP compara en clasificación


def tamano_muestra(modelo, filas):
    """Filas que se van a explicar si el dataset supera el máximo; None si se explica entero."""
    clasificacion = isinstance(modelo, Pipeline) and hasattr(modelo[-1], 'predict_proba')
    maximo, muestra = FILAS_CLASIFICACION if clasificacion else FILAS_REGRESION
    return muestra if filas > maximo else None


def clases_explicadas(modelo, y, nombres=None):
    """
    Nombres de las clases, en el orden de predict_proba, y posición de la menos frecuente.

    Args:
        modelo: Pipeline de clasificación
        y (pd.Series): Variable objetivo del dataset
        nombres (list): Etiquetas originales, si el benchmarking las codificó
    """
    nombres = [str(n) for n in (nombres or modelo[-1].classes_)]
    conteo = y.astype(str).value_counts()
    return nombres, min(range(len(nombres)), key=lambda i: conteo.get(nombres[i], 0))


def alcance_explicacion(nombres, minoritaria):
    """Qué probabilidad explican las importancias, para la pantalla y el reporte."""
    if len(nombres) == 2:
        return f"Se explica la probabilidad de la clase «{nombres[minoritaria]}», la menos frecuente."
    return f"Las importancias promedian las {len(nombres)} clases: {', '.join(nombres)}."

def importancias_por_variable(importancias):
    """
    Convierte la tabla de importancias en {variable: valor}, el formato que lee el reporte.
    """
    return {str(fila.feature): float(fila.importance) for fila in importancias.itertuples()}


def _explicar_por_lotes(explainer, datos, al_avanzar):
    """
    Explica `datos` de a LOTE_FILAS filas y avisa el avance. Cada fila se explica sola, así que
    el resultado es el mismo que explicar todo junto; solo permite mostrar cuánto falta.
    """
    total = len(datos)
    partes = []
    for desde in range(0, total, LOTE_FILAS):
        # silent: la barra de la consola de SHAP saldría una vez por lote; el avance lo muestra la pantalla
        partes.append(explainer(datos[desde:desde + LOTE_FILAS], silent=True))
        if al_avanzar:
            al_avanzar(min(desde + LOTE_FILAS, total), total, "Calculando SHAP")
    return shap.Explanation(
        values=np.concatenate([p.values for p in partes]),
        base_values=np.concatenate([p.base_values for p in partes]),
        data=datos,
    )


def obtener_importancias_shap(modelo, X, id_sesion, usuario, max_display=15, al_avanzar=None):
    """
    Calcula los valores SHAP y la importancia de cada feature para el modelo dado.
    Args:
        modelo: Pipeline de imputación, escalado y modelo, como lo arma el benchmarking
        X: DataFrame de features sin imputar ni escalar
        id_sesion (str): ID de sesión para trazabilidad
        usuario (str): Usuario que ejecuta la acción
        max_display: Máximo de features a mostrar
        al_avanzar: opcional, al_avanzar(filas_hechas, filas_totales, texto) tras cada lote de filas
    Returns:
        importancias: DataFrame con importancia media de cada feature
        shap_values: Valores SHAP calculados, con las filas explicadas en .data, sin escalar y con
            sus faltantes como NaN.
            En clasificación tienen una tercera dimensión: la clase.
    """
    try:
        log_audit(
            usuario=usuario,
            accion="INICIO_EXPLICACION_SHAP",
            entidad="explicador",
            id_entidad="N/A",
            detalles=f"Cálculo de importancias SHAP para modelo {nombre_estimador(modelo)}",
            id_sesion=id_sesion
        )

        if not isinstance(modelo, Pipeline):
            raise ValueError(
                "Este modelo se entrenó antes de que el escalado se guardara con él. "
                "Volver a entrenar para poder explicarlo."
            )

        # Validar que X no tenga columnas no numéricas
        non_numeric_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
        if non_numeric_cols:
            raise ValueError(
                f"El dataset contiene columnas no numéricas: {non_numeric_cols}. "
                "Aplicá las transformaciones necesarias antes de explicar el modelo."
            )

        # Sampling para datasets grandes (SHAP es O(n²) en tiempo)
        X_shap = X
        muestra = tamano_muestra(modelo, len(X))
        if muestra:
            X_shap = X.sample(n=muestra, random_state=SEMILLA)
            log_audit(
                usuario=usuario,
                accion="SHAP_SAMPLING_APLICADO",
                entidad="explicador",
                id_entidad="N/A",
                detalles=f"Dataset reducido de {len(X)} a {muestra} filas para cálculo SHAP",
                id_sesion=id_sesion
            )

        # SHAP explica el estimador final, así que necesita los datos tal como él los ve:
        # completos, escalados y sin nombres de columna, igual que en el entrenamiento
        datos_shap = modelo[:-1].transform(X_shap.to_numpy(dtype=float))
        if np.isnan(datos_shap).any():
            raise ValueError(
                "El dataset tiene valores faltantes y este modelo se entrenó antes de que la forma "
                "de completarlos se guardara con él. Volver a entrenar para poder explicarlo."
            )
        modelo = modelo[-1]

        # Se explica una función y no el objeto: así sirve para cualquier algoritmo
        if hasattr(modelo, 'predict_proba'):
            fondo = shap.sample(datos_shap, FILAS_FONDO, random_state=SEMILLA)
            explainer = shap.Explainer(modelo.predict_proba, fondo, seed=SEMILLA)
        else:
            explainer = shap.Explainer(modelo.predict, datos_shap)

        shap_values = _explicar_por_lotes(explainer, datos_shap, al_avanzar)
        # Para el gráfico: las filas explicadas, en sus unidades originales
        shap_values.data = X_shap.to_numpy(dtype=float)
        shap_values.feature_names = list(X_shap.columns)

        # Importancia media absoluta; en clasificación, promediada entre clases
        magnitud = np.abs(shap_values.values).mean(axis=0)
        if magnitud.ndim == 2:
            magnitud = magnitud.mean(axis=1)
        importancias = pd.DataFrame({
            'feature': X_shap.columns,
            'importance': magnitud
        }).sort_values('importance', ascending=False).head(max_display)

        log_audit(
            usuario=usuario,
            accion="EXPLICACION_SHAP_EXITOSA",
            entidad="explicador",
            id_entidad="N/A",
            detalles=f"Importancias SHAP calculadas correctamente para modelo {nombre_estimador(modelo)}"
                     + (f" (muestra de {muestra} filas)" if muestra else ""),
            id_sesion=id_sesion
        )
        return importancias, shap_values
    except Exception as e:
        log_audit(
            usuario=usuario,
            accion="ERROR_EXPLICACION_SHAP",
            entidad="explicador",
            id_entidad="N/A",
            detalles=f"Error al calcular importancias SHAP: {str(e)}",
            id_sesion=id_sesion
        )
        raise
