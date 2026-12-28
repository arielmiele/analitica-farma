"""
Operaciones CRUD sobre la tabla usuarios.
Soporta SQLite (local) y Supabase (cloud) según DB_BACKEND.
"""
from typing import Optional, Dict
from src.database.backend import elegir
from src.database.formatos import ahora_utc
from src.database.sqlite_conn import conexion

# Sin hash_password: el listado llega hasta la pantalla
_COLUMNAS_LISTADO = "id, nombre, email, rol, activo, debe_cambiar_password, fecha_creacion"


def obtener_usuario_por_email(email: str) -> Optional[Dict]:
    """Devuelve los datos del usuario activo con ese email, o None si no existe."""
    return elegir(_obtener_usuario_por_email_sqlite, _obtener_usuario_por_email_supabase)(email)


def actualizar_password(id_usuario: int, hash_password: str, *, debe_cambiar: bool) -> None:
    """
    Args:
        debe_cambiar (bool): si es temporal, y hay que cambiarla al entrar
    """
    elegir(_actualizar_password_sqlite, _actualizar_password_supabase)(id_usuario, hash_password, int(debe_cambiar))


def listar_usuarios() -> list[Dict]:
    """Todas las cuentas, también las desactivadas, en el orden en que se crearon."""
    return elegir(_listar_usuarios_sqlite, _listar_usuarios_supabase)()


def crear_usuario(nombre: str, email: str, hash_password: str, rol: str) -> int:
    """
    Crea una cuenta activa, con una contraseña temporal que hay que cambiar al entrar.

    Returns:
        int: el id de la cuenta
    """
    return elegir(_crear_usuario_sqlite, _crear_usuario_supabase)(nombre, email, hash_password, rol)


def actualizar_activo(id_usuario: int, activo: bool) -> None:
    elegir(_actualizar_activo_sqlite, _actualizar_activo_supabase)(id_usuario, int(activo))


def actualizar_rol(id_usuario: int, rol: str) -> None:
    elegir(_actualizar_rol_sqlite, _actualizar_rol_supabase)(id_usuario, rol)


def cargar_credentials_para_auth() -> Dict:
    """
    Carga usuarios activos en el formato que espera streamlit-authenticator.
    Usa el email como clave de usuario (username).
    """
    return elegir(_cargar_credentials_sqlite, _cargar_credentials_supabase)()


# ── Implementación SQLite ─────────────────────────────────────────────────────

def _obtener_usuario_por_email_sqlite(email: str) -> Optional[Dict]:
    with conexion() as conn:
        row = conn.execute(
            "SELECT id, nombre, email, hash_password, rol, activo, debe_cambiar_password "
            "FROM usuarios WHERE email = ? AND activo = 1",
            (email.strip().lower(),),
        ).fetchone()
        return dict(row) if row else None


def _actualizar_password_sqlite(id_usuario, hash_password, debe_cambiar) -> None:
    with conexion() as conn:
        conn.execute(
            "UPDATE usuarios SET hash_password = ?, debe_cambiar_password = ? WHERE id = ?",
            (hash_password, debe_cambiar, id_usuario),
        )


def _listar_usuarios_sqlite() -> list[Dict]:
    with conexion() as conn:
        return [dict(fila) for fila in conn.execute(f"SELECT {_COLUMNAS_LISTADO} FROM usuarios ORDER BY id")]


def _crear_usuario_sqlite(nombre, email, hash_password, rol) -> int:
    with conexion() as conn:
        return conn.execute(
            """INSERT INTO usuarios (nombre, email, hash_password, rol, activo, debe_cambiar_password, fecha_creacion)
               VALUES (?, ?, ?, ?, 1, 1, ?)""",
            (nombre, email, hash_password, rol, ahora_utc()),
        ).lastrowid


def _actualizar_activo_sqlite(id_usuario, activo) -> None:
    with conexion() as conn:
        conn.execute("UPDATE usuarios SET activo = ? WHERE id = ?", (activo, id_usuario))


def _actualizar_rol_sqlite(id_usuario, rol) -> None:
    with conexion() as conn:
        conn.execute("UPDATE usuarios SET rol = ? WHERE id = ?", (rol, id_usuario))


def _cargar_credentials_sqlite() -> Dict:
    with conexion() as conn:
        rows = conn.execute(
            "SELECT nombre, email, hash_password FROM usuarios WHERE activo = 1"
        ).fetchall()

    usernames = {}
    for row in rows:
        usernames[row["email"]] = {
            "email": row["email"],
            "name": row["nombre"],
            "password": row["hash_password"],
        }
    return {"usernames": usernames}


# ── Implementación Supabase ───────────────────────────────────────────────────

def _obtener_usuario_por_email_supabase(email: str) -> Optional[Dict]:
    from src.database.supabase_conn import get_client
    client = get_client()
    result = client.table("usuarios").select("id, nombre, email, hash_password, rol, activo, debe_cambiar_password") \
        .eq("email", email.strip().lower()).eq("activo", 1).limit(1).execute()
    if result.data:
        return result.data[0]
    return None


def _actualizar_password_supabase(id_usuario, hash_password, debe_cambiar) -> None:
    from src.database.supabase_conn import get_client
    get_client().table("usuarios") \
        .update({"hash_password": hash_password, "debe_cambiar_password": debe_cambiar}) \
        .eq("id", id_usuario).execute()


def _listar_usuarios_supabase() -> list[Dict]:
    from src.database.supabase_conn import get_client
    return get_client().table("usuarios").select(_COLUMNAS_LISTADO).order("id").execute().data


def _crear_usuario_supabase(nombre, email, hash_password, rol) -> int:
    from src.database.supabase_conn import get_client
    result = get_client().table("usuarios").insert({
        "nombre": nombre,
        "email": email,
        "hash_password": hash_password,
        "rol": rol,
        "activo": 1,
        "debe_cambiar_password": 1,
    }).execute()
    return result.data[0]["id"]


def _actualizar_activo_supabase(id_usuario, activo) -> None:
    from src.database.supabase_conn import get_client
    get_client().table("usuarios").update({"activo": activo}).eq("id", id_usuario).execute()


def _actualizar_rol_supabase(id_usuario, rol) -> None:
    from src.database.supabase_conn import get_client
    get_client().table("usuarios").update({"rol": rol}).eq("id", id_usuario).execute()


def _cargar_credentials_supabase() -> Dict:
    from src.database.supabase_conn import get_client
    client = get_client()
    result = client.table("usuarios").select("nombre, email, hash_password") \
        .eq("activo", 1).execute()
    usernames = {}
    for row in result.data:
        usernames[row["email"]] = {
            "email": row["email"],
            "name": row["nombre"],
            "password": row["hash_password"],
        }
    return {"usernames": usernames}
