"""
Fechas de la aplicación: se guardan en UTC y se muestran rotuladas, para que la hora sea la
misma en una máquina local y en la nube y coincida con la de la auditoría.
"""
from datetime import datetime, timezone

_FORMATO = "%d/%m/%Y %H:%M UTC"


def ahora_utc() -> str:
    """Fecha y hora actuales en UTC, por ejemplo 2026-01-31T18:05:09+00:00."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def legible(fecha):
    """
    Para mostrar una fecha guardada. Las anteriores, en hora local y sin zona, y lo que no sea
    una fecha se devuelven como están: no se puede saber de qué zona son.
    """
    try:
        momento = datetime.fromisoformat(fecha)
    except (TypeError, ValueError):  # None, NaN o un texto que no es una fecha ISO
        return fecha
    if momento.tzinfo is None:
        return fecha
    return momento.astimezone(timezone.utc).strftime(_FORMATO)
