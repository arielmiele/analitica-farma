"""
Ficha de reproducibilidad: lo que hace falta saber para repetir un entrenamiento. Se toma al
entrenar, porque al generar el reporte la semilla y las versiones pueden ser otras.
"""
import platform
from importlib.metadata import version
from typing import Dict, Optional

from src.config.ajustes import SEMILLA
from src.database.formatos import ahora_utc
from src.modelos.particion import PLIEGUES_CV

# Las que intervienen en el cálculo; las de interfaz y gráficos no cambian un resultado
LIBRERIAS = ("scikit-learn", "numpy", "pandas", "scipy", "joblib")


def ficha_de_entrenamiento(fechas: Optional[Dict] = None) -> Dict:
    """
    Args:
        fechas (dict, opcional): {'opcion', 'columnas'} si había columnas de fecha; None si no
    """
    return {
        "fecha": ahora_utc(),
        "semilla": SEMILLA,
        "pliegues": PLIEGUES_CV,
        "versiones": {"Python": platform.python_version(), **{nombre: version(nombre) for nombre in LIBRERIAS}},
        "fechas": fechas,
    }
