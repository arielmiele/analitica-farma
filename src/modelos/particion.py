"""
Reglas de la partición train/test y de la validación cruzada según las muestras por clase.
"""
import math
from typing import List, Tuple

import pandas as pd

PLIEGUES_CV = 5


def revisar_estratificacion(y: pd.Series, test_size: float) -> Tuple[bool, List[str]]:
    """
    Estratificar exige 2 filas por clase y lugar para todas las clases en ambas partes.

    Returns:
        Tuple: si se puede, y el aviso para el usuario cuando no
    """
    conteo = y.value_counts(dropna=False)
    conteo = conteo[conteo > 0]  # una columna 'category' cuenta también las categorías sin filas
    filas_test = math.ceil(len(y) * test_size)
    escasas = [f"'{clase}' ({filas} fila)" for clase, filas in conteo.items() if filas < 2]
    if escasas:
        motivo = f"estas clases tienen una sola fila: {', '.join(escasas)}"
    elif min(filas_test, len(y) - filas_test) < len(conteo):
        motivo = f"las {len(conteo)} clases no entran en las {filas_test} filas de prueba"
    else:
        return True, []
    return False, [f"No se estratificó la partición porque {motivo}. La división es aleatoria "
                   "y puede no respetar la proporción de clases."]


def aviso_pocas_muestras(y: pd.Series, y_train: pd.Series) -> List[str]:
    """La validación cruzada necesita al menos una fila de cada clase por pliegue."""
    en_train = y_train.value_counts(dropna=False).reindex(y.unique(), fill_value=0)
    escasas = [f"'{clase}' ({filas})" for clase, filas in en_train.items() if filas < PLIEGUES_CV]
    if not escasas:
        return []
    return [f"Clases con menos de {PLIEGUES_CV} filas de entrenamiento: {', '.join(escasas)}. "
            "La validación cruzada de esas clases no es fiable."]
