"""
Operaciones CRUD sobre la tabla usuarios.
Soporta SQLite (local) y Supabase (cloud) según DB_BACKEND.
"""
from typing import Optional, Dict
from src.database.backend import elegir
from src.database.sqlite_conn import conexion


def obtener_usuario_por_email(email: str) -> Optional[Dict]:
    """Devuelve los datos del usuario activo con ese email, o None si no existe."""
    return elegir(_obtener_usuario_por_email_sqlite, _obtener_usuario_por_email_supabase)(email)


def actualizar_password(id_usuario: int, hash_password: str, *, debe_cambiar: bool) -> None:
    """
    Args:
        debe_cambiar (bool): si es temporal, y hay que cambiarla al entrar
    """
    elegir(_actualizar_password_sqlite, _actualizar_password_supabase)(id_usuario, hash_password, int(debe_cambiar))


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
