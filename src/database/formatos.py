"""
Formatos con los que se guardan los datos, iguales en los dos backends.
"""
import json
from datetime import datetime, timezone


def ahora_utc() -> str:
    """Fecha y hora actuales en UTC, por ejemplo 2026-01-31T18:05:09+00:00."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def a_json(valor):
    """
    Versión de `valor` que se puede enviar como JSON a Supabase.

    Lo que JSON no conoce (fechas, objetos de SHAP) se guarda como texto, igual que en SQLite.
    NaN e infinito pasan a None porque las columnas JSONB los rechazan.
    """
    return json.loads(json.dumps(valor, default=str), parse_constant=lambda _: None)
