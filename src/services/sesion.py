"""Caso de uso: abrir y cerrar la sesión registrada en la base."""
from src.audit.logger import log_audit
from src.database import sesiones_db


def crear(usuario_id: int) -> str:
    return sesiones_db.crear_sesion(usuario_id)


def cerrar(id_sesion: str, usuario) -> None:
    try:
        sesiones_db.cerrar_sesion(id_sesion)
    except Exception as e:
        # Cerrar la sesión en la base es secundario: el usuario tiene que poder salir igual
        log_audit(
            usuario=usuario,
            accion="ERROR_CERRAR_SESION",
            entidad="session_manager",
            id_entidad=id_sesion,
            detalles=f"No se registró el fin de la sesión: {e}",
            id_sesion=id_sesion,
        )
