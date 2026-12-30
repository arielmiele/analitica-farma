"""Tablas comparativas de modelos, listas para mostrar."""
import pandas as pd

from src.config.fechas import legible
from src.modelos import criterios

METRICAS_CLASIFICACION = {
    "accuracy": "Accuracy", "precision_macro": "Precision macro", "recall_macro": "Recall macro", "f1_macro": "F1 macro",
}
# Las de los entrenamientos que guardaban el promedio ponderado por clase
METRICAS_PONDERADAS = {
    "accuracy": "Accuracy", "precision": "Precision pond.", "recall": "Recall pond.", "f1": "F1 pond.",
}
METRICAS_REGRESION = {"r2": "R²", "mse": "MSE", "rmse": "RMSE", "mae": "MAE"}
_NOMBRES = {**METRICAS_CLASIFICACION, **METRICAS_PONDERADAS, **METRICAS_REGRESION}

SIN_PUNTAJE = "sin puntaje"


def metricas_de(resultados: dict) -> dict:
    """Clave y etiqueta de cada métrica de prueba que tiene este entrenamiento."""
    if resultados["tipo_problema"] != "clasificacion":
        return METRICAS_REGRESION
    ponderadas = any("f1" in m.get("metricas", {}) for m in resultados["modelos_exitosos"])
    return METRICAS_PONDERADAS if ponderadas else METRICAS_CLASIFICACION


def nombre_de_metrica(clave: str) -> str:
    return _NOMBRES.get(clave, clave)


def puntaje_cv(modelo: dict, metrica: str, resultados: dict) -> str:
    """El puntaje de validación cruzada con su desviación, para mostrar."""
    puntaje = criterios.puntaje(modelo, metrica, resultados)
    return f"{puntaje[0]:.4f} ± {puntaje[1]:.4f}" if puntaje else SIN_PUNTAJE


def resumen_de_modelo(modelo: dict, metrica: str, resultados: dict) -> dict:
    """Lo principal de un modelo: el puntaje con el que se compara y cómo le fue en la prueba."""
    de_prueba = criterios.metrica_de_prueba(modelo, metrica, resultados["tipo_problema"])
    return {
        criterios.en_validacion_cruzada(metrica): puntaje_cv(modelo, metrica, resultados),
        f"{nombre_de_metrica(de_prueba)} (prueba)": f"{modelo['metricas'][de_prueba]:.4f}",
    }


def tabla_benchmarking(resultados: dict) -> pd.DataFrame:
    """Una fila por modelo, con las métricas ya formateadas."""
    metrica = criterios.metrica_del_entrenamiento(resultados)
    filas = []
    for modelo in resultados["modelos_exitosos"]:
        fila = {"Modelo": modelo["nombre"], "Validación cruzada": puntaje_cv(modelo, metrica, resultados)}
        for clave, etiqueta in metricas_de(resultados).items():
            fila[etiqueta] = f"{modelo['metricas'][clave]:.4f}"
        fila["Tiempo (s)"] = f"{modelo['tiempo_entrenamiento']:.4f}"
        filas.append(fila)
    return pd.DataFrame(filas)


def tabla_benchmarkings(previos: list) -> pd.DataFrame:
    """Los benchmarkings guardados, para elegir cuál abrir."""
    columnas = {
        "id": "ID", "tipo_problema": "Tipo de problema", "variable_objetivo": "Variable objetivo",
        "modelos_exitosos": "Modelos exitosos", "modelos_fallidos": "Modelos fallidos",
        "mejor_modelo": "Mejor modelo", "fecha": "Fecha",
    }
    tabla = pd.DataFrame(previos)[list(columnas)]
    return tabla.assign(fecha=tabla["fecha"].map(legible)).rename(columns=columnas)


def tabla_historial(historial: list) -> pd.DataFrame:
    tabla = pd.DataFrame(historial)
    if "timestamp" in tabla:
        tabla["timestamp"] = tabla["timestamp"].map(legible)
    return tabla.rename(columns={
        "id": "ID",
        "dataset_nombre": "Dataset",
        "tipo_problema": "Tipo",
        "variable_objetivo": "Variable objetivo",
        "modelo_ganador": "Mejor modelo",
        "metrica_nombre": "Métrica",
        "metrica_valor": "Valor",
        "modelos_exitosos": "Exitosos",
        "total_modelos": "Total",
        "duracion_segundos": "Duración (s)",
        "timestamp": "Fecha",
    })


def tabla_recomendacion(recomendacion: dict, resultados: dict) -> pd.DataFrame:
    """Los puntajes de validación cruzada de todos los modelos, del mejor al peor según el criterio elegido."""
    nombre = recomendacion["modelo_recomendado"]["nombre"]
    columnas = criterios.disponibles(resultados)
    filas = []
    for modelo in criterios.ordenar(resultados["modelos_exitosos"], recomendacion["metrica"], resultados):
        fila = {"Modelo": modelo["nombre"]}
        for clave, etiqueta in columnas.items():
            puntaje = criterios.puntaje(modelo, clave, resultados)
            fila[etiqueta] = puntaje[0] if puntaje else float("nan")
        filas.append({**fila, "Tiempo (s)": modelo["tiempo_entrenamiento"], "Recomendado": modelo["nombre"] == nombre})
    return pd.DataFrame(filas)
