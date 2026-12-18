"""Tablas comparativas de modelos, listas para mostrar."""
import pandas as pd

METRICAS_CLASIFICACION = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1-Score"}
METRICAS_REGRESION = {"r2": "R²", "mse": "MSE", "rmse": "RMSE", "mae": "MAE"}


def metricas_de(tipo_problema: str) -> dict:
    """Clave de cada métrica y su etiqueta, según el tipo de problema."""
    return METRICAS_CLASIFICACION if tipo_problema == "clasificacion" else METRICAS_REGRESION


def tabla_benchmarking(resultados: dict) -> pd.DataFrame:
    """Una fila por modelo, con las métricas ya formateadas."""
    etiquetas = metricas_de(resultados["tipo_problema"])
    filas = []
    for modelo in resultados["modelos_exitosos"]:
        metricas = modelo["metricas"]
        fila = {"Modelo": modelo["nombre"], "Tiempo (s)": f"{modelo['tiempo_entrenamiento']:.4f}"}
        fila.update({etiqueta: f"{metricas[clave]:.4f}" for clave, etiqueta in etiquetas.items()})
        fila["CV Score"] = f"{metricas['cv_score_media']:.4f} ± {metricas['cv_score_std']:.4f}"
        filas.append(fila)
    return pd.DataFrame(filas)


def tabla_benchmarkings(previos: list) -> pd.DataFrame:
    """Los benchmarkings guardados, para elegir cuál abrir."""
    columnas = {
        "id": "ID", "tipo_problema": "Tipo de problema", "variable_objetivo": "Variable objetivo",
        "modelos_exitosos": "Modelos exitosos", "modelos_fallidos": "Modelos fallidos",
        "mejor_modelo": "Mejor modelo", "fecha": "Fecha",
    }
    return pd.DataFrame(previos)[list(columnas)].rename(columns=columnas)


def tabla_historial(historial: list) -> pd.DataFrame:
    return pd.DataFrame(historial).rename(columns={
        "id": "ID",
        "dataset_nombre": "Dataset / Objetivo",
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
    """Todos los modelos, ordenados por el criterio elegido y con el recomendado marcado."""
    etiquetas = metricas_de(recomendacion["tipo_problema"])
    nombre = recomendacion["modelo_recomendado"]["nombre"]
    filas = [
        {
            "Modelo": m["nombre"],
            **{etiqueta: m["metricas"][clave] for clave, etiqueta in etiquetas.items()},
            "Tiempo (s)": m["tiempo_entrenamiento"],
            "Recomendado": m["nombre"] == nombre,
        }
        for m in resultados["modelos_exitosos"]
    ]
    criterio = recomendacion["criterio_usado"]
    # En los errores, menos es mejor
    return pd.DataFrame(filas).sort_values(by=etiquetas[criterio], ascending=criterio in ["rmse", "mae", "mse"])
