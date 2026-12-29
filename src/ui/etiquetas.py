"""Nombres para mostrar de lo que internamente se guarda en minúsculas, sin tildes o como tipo de pandas."""
import pandas as pd

_PROBLEMAS = {"clasificacion": "Clasificación", "regresion": "Regresión"}

_METRICAS = {
    "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1-Score",
    "r2": "R²", "mse": "MSE", "rmse": "RMSE", "mae": "MAE",
    "cv_score_media": "Validación cruzada (media)", "cv_score_std": "Validación cruzada (desviación)",
}


def problema(tipo) -> str:
    """'clasificacion' -> 'Clasificación'. Sin tipo (por ejemplo, tras «Cambiar tipo de problema»): «Sin definir»."""
    return _PROBLEMAS.get(tipo, "Sin definir")


def metrica(clave: str) -> str:
    return _METRICAS.get(clave, clave.replace("_", " ").capitalize())


def tipo_de_dato(dtype) -> str:
    """El tipo de una columna con palabras que no exijan saber pandas."""
    if pd.api.types.is_bool_dtype(dtype):
        return "lógico"
    if pd.api.types.is_integer_dtype(dtype):
        return "entero"
    if pd.api.types.is_float_dtype(dtype):
        return "decimal"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "fecha"
    if isinstance(dtype, pd.CategoricalDtype):
        return "categoría"
    return "texto"


def contar(cantidad: int, singular: str, plural: str) -> str:
    """contar(1, "fila", "filas") -> '1 fila'."""
    return f"{cantidad} {singular if cantidad == 1 else plural}"
