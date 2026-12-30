"""
Formatos con los que se guardan los datos, iguales en los dos backends.
"""
import json


def a_json(valor):
    """
    Versión de `valor` que se puede enviar como JSON a Supabase.

    Lo que JSON no conoce (fechas, objetos de SHAP) se guarda como texto, igual que en SQLite.
    NaN e infinito pasan a None porque las columnas JSONB los rechazan.
    """
    return json.loads(json.dumps(valor, default=str), parse_constant=lambda _: None)
