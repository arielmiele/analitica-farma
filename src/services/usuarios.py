"""Casos de uso sobre las cuentas. Ninguna contraseña ni hash llega a la auditoría."""
import bcrypt

from src.audit.logger import log_audit
from src.database import usuarios_db
from src.errores import ErrorDeOperacion, al_fallar

LARGO_MINIMO = 12
_BYTES_MAXIMOS = 72  # bcrypt ignora lo que venga después


def _hash(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def _por_que_no_sirve(nueva: str, repetida: str, actual: str) -> str | None:
    if nueva != repetida:
        return "Las dos contraseñas nuevas no coinciden."
    if len(nueva) < LARGO_MINIMO:
        return f"La contraseña nueva tiene que tener al menos {LARGO_MINIMO} caracteres."
    if len(nueva.encode()) > _BYTES_MAXIMOS:
        return "La contraseña nueva es demasiado larga."
    if nueva != nueva.strip():
        return "La contraseña nueva no puede empezar ni terminar con espacios."  # el login los recorta
    if nueva == actual:
        return "La contraseña nueva tiene que ser distinta de la actual."
    return None


def cambiar_password(email: str, actual: str, nueva: str, repetida: str, id_sesion: str) -> None:
    """
    Cambia la contraseña de quien tiene la sesión abierta.

    Raises:
        ErrorDeOperacion: con el motivo, si no se cambió
    """
    with al_fallar("No se pudo leer la cuenta"):
        usuario = usuarios_db.obtener_usuario_por_email(email)
    if not usuario:
        raise ErrorDeOperacion("La cuenta ya no está activa.")

    def auditar(accion, detalles):
        log_audit(
            usuario=str(usuario["id"]),
            accion=accion,
            entidad="usuarios",
            id_entidad=str(usuario["id"]),
            detalles=detalles,
            id_sesion=id_sesion,
        )

    if not bcrypt.checkpw(actual.encode()[:_BYTES_MAXIMOS], usuario["hash_password"].encode()):
        auditar("CONTRASENA_ACTUAL_INCORRECTA", "Se intentó cambiar la contraseña sin la actual.")
        raise ErrorDeOperacion("La contraseña actual no es correcta.")
    motivo = _por_que_no_sirve(nueva, repetida, actual)
    if motivo:
        raise ErrorDeOperacion(motivo)

    try:
        with al_fallar("No se pudo guardar la contraseña"):
            usuarios_db.actualizar_password(usuario["id"], _hash(nueva), debe_cambiar=False)
    except ErrorDeOperacion as e:
        auditar("ERROR_CAMBIAR_CONTRASENA", str(e))
        raise
    auditar("CONTRASENA_CAMBIADA", "Cambio de la propia contraseña.")
