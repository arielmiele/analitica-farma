"""Casos de uso sobre las cuentas. Ninguna contraseña ni hash llega a la auditoría."""
import re
import secrets
from contextlib import contextmanager

import bcrypt

from src.audit.logger import log_audit
from src.database import usuarios_db
from src.errores import ErrorDeOperacion, al_fallar

LARGO_MINIMO = 12
_BYTES_MAXIMOS = 72  # bcrypt ignora lo que venga después

ADMIN = "admin"
ROLES = ("usuario", ADMIN)
_CORREO = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")

# Sin los que se confunden al dictarla o copiarla a mano (0 O 1 l I)
_ALFABETO_TEMPORAL = "abcdefghijkmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789"
_LARGO_TEMPORAL = 16


class SinPermiso(ErrorDeOperacion):
    """Quien pide la acción no es un administrador activo."""


def _hash(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def _auditar(id_actor, accion, id_afectado, detalles, id_sesion):
    log_audit(
        usuario=str(id_actor),
        accion=accion,
        entidad="usuarios",
        id_entidad=str(id_afectado),
        detalles=detalles,
        id_sesion=id_sesion,
    )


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
        _auditar(usuario["id"], accion, usuario["id"], detalles, id_sesion)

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


# ── Gestión, solo para administradores ───────────────────────────────────────
# El permiso se comprueba acá y contra la base: que la página no aparezca en el menú no protege
# nada, y el rol de la sesión puede haber cambiado desde que se inició.

def listar(id_actor: int) -> list[dict]:
    """
    Todas las cuentas, sin sus hashes.

    Raises:
        SinPermiso: si quien las pide no es un administrador activo
        ErrorDeOperacion: si no se pudieron leer
    """
    with al_fallar("No se pudieron leer las cuentas"):
        cuentas = usuarios_db.listar_usuarios()
    if not any(c["id"] == id_actor and c["activo"] and c["rol"] == ADMIN for c in cuentas):
        raise SinPermiso("Solo un administrador activo puede gestionar usuarios.")
    return cuentas


def _cuentas_para(que: str, id_actor: int, id_sesion: str) -> list[dict]:
    """Como `listar`, pero deja rastro del rechazo. `listar` no: corre en cada dibujo de la página."""
    try:
        return listar(id_actor)
    except SinPermiso:
        _auditar(id_actor, "GESTION_USUARIOS_DENEGADA", id_actor, f"Sin permiso para {que}.", id_sesion)
        raise


def _otra_cuenta(que: str, id_actor: int, id_usuario: int, id_sesion: str) -> dict:
    """La cuenta sobre la que se actúa. Nunca la propia: así siempre queda un administrador activo."""
    cuentas = _cuentas_para(que, id_actor, id_sesion)
    if id_usuario == id_actor:
        raise ErrorDeOperacion("La propia cuenta no se gestiona desde acá. La contraseña se cambia en «Mi cuenta».")
    for cuenta in cuentas:
        if cuenta["id"] == id_usuario:
            return cuenta
    raise ErrorDeOperacion("La cuenta no existe.")


@contextmanager
def _guardando(que: str, id_actor: int, id_afectado, id_sesion: str):
    try:
        with al_fallar(f"No se pudo {que}"):
            yield
    except ErrorDeOperacion as e:
        _auditar(id_actor, "ERROR_GESTION_USUARIOS", id_afectado, str(e), id_sesion)
        raise


def _generar_temporal() -> str:
    return "".join(secrets.choice(_ALFABETO_TEMPORAL) for _ in range(_LARGO_TEMPORAL))


def _exigir_rol_valido(rol: str) -> None:
    if rol not in ROLES:
        raise ErrorDeOperacion(f"El rol tiene que ser uno de estos: {', '.join(ROLES)}.")


def crear(nombre: str, email: str, rol: str, *, id_actor: int, id_sesion: str) -> str:
    """
    Crea una cuenta activa.

    Returns:
        str: la contraseña temporal. No queda guardada en ningún lado: hay que mostrarla ahora

    Raises:
        ErrorDeOperacion: con el motivo, si no se creó
    """
    que = "crear la cuenta"
    cuentas = _cuentas_para(que, id_actor, id_sesion)
    nombre, email = nombre.strip(), email.strip().lower()  # el login busca el correo en minúsculas
    if not nombre:
        raise ErrorDeOperacion("Falta el nombre.")
    if not _CORREO.fullmatch(email):
        raise ErrorDeOperacion("El correo no es válido.")
    if any(c["email"].lower() == email for c in cuentas):
        raise ErrorDeOperacion("Ya hay una cuenta con ese correo.")
    _exigir_rol_valido(rol)

    temporal = _generar_temporal()
    with _guardando(que, id_actor, "N/A", id_sesion):
        id_usuario = usuarios_db.crear_usuario(nombre, email, _hash(temporal), rol)
    _auditar(id_actor, "USUARIO_CREADO", id_usuario, f"Cuenta nueva con rol {rol}.", id_sesion)
    return temporal


def cambiar_activo(id_usuario: int, activo: bool, *, id_actor: int, id_sesion: str) -> None:
    """Desactivar impide volver a entrar; no corta una sesión ya abierta."""
    que = "activar la cuenta" if activo else "desactivar la cuenta"
    _otra_cuenta(que, id_actor, id_usuario, id_sesion)
    with _guardando(que, id_actor, id_usuario, id_sesion):
        usuarios_db.actualizar_activo(id_usuario, activo)
    if activo:
        _auditar(id_actor, "USUARIO_ACTIVADO", id_usuario, "Puede volver a iniciar sesión.", id_sesion)
    else:
        _auditar(id_actor, "USUARIO_DESACTIVADO", id_usuario, "Ya no puede iniciar sesión.", id_sesion)


def cambiar_rol(id_usuario: int, rol: str, *, id_actor: int, id_sesion: str) -> None:
    que = "cambiar el rol"
    anterior = _otra_cuenta(que, id_actor, id_usuario, id_sesion)["rol"]
    _exigir_rol_valido(rol)
    with _guardando(que, id_actor, id_usuario, id_sesion):
        usuarios_db.actualizar_rol(id_usuario, rol)
    _auditar(id_actor, "ROL_CAMBIADO", id_usuario, f"De {anterior} a {rol}.", id_sesion)


def restablecer_password(id_usuario: int, *, id_actor: int, id_sesion: str) -> str:
    """
    Reemplaza la contraseña de otra cuenta por una temporal.

    Returns:
        str: la contraseña temporal; igual que en `crear`, hay que mostrarla ahora
    """
    que = "restablecer la contraseña"
    _otra_cuenta(que, id_actor, id_usuario, id_sesion)
    temporal = _generar_temporal()
    with _guardando(que, id_actor, id_usuario, id_sesion):
        usuarios_db.actualizar_password(id_usuario, _hash(temporal), debe_cambiar=True)
    _auditar(id_actor, "CONTRASENA_RESTABLECIDA", id_usuario, "Contraseña temporal nueva.", id_sesion)
    return temporal
