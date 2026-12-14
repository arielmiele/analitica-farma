"""
Registro de eventos en la tabla auditoria. log_audit es el único camino de escritura.
"""
import logging
from datetime import datetime, timezone
from typing import Optional


def log_audit(
    *,  # solo por nombre: un orden equivocado guardaba los campos cruzados sin error
    usuario,
    accion: str,
    entidad: str,
    id_entidad: str,
    detalles: str,
    id_sesion: Optional[str] = None,
) -> None:
    """
    Registra una acción en la tabla auditoria del backend activo.

    No lanza excepciones: si la escritura falla, el evento completo y el error
    quedan en stderr.
    """
    evento = {
        "usuario": str(usuario),
        "accion": accion,
        "entidad": entidad,
        "id_entidad": str(id_entidad),
        "detalles": detalles,
        "id_sesion": id_sesion,
    }
    try:
        from src.database.auditoria_db import registrar_auditoria
        registrar_auditoria(**evento)
    except Exception:
        # No se relanza: un fallo de auditoría no debe cortar el trabajo del usuario
        logging.getLogger("auditoria").exception(
            "Evento de auditoría perdido (%s): %s",
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
            evento,
        )
