"""
Operaciones sobre la tabla sesiones.
Soporta SQLite (local) y Supabase (cloud) según DB_BACKEND.
"""
import uuid
from src.database.backend import elegir
from src.database.sqlite_conn import conexion
from src.database.formatos import ahora_utc


def crear_sesion(id_usuario: int) -> str:
    """Genera un UUID de sesión, lo registra y lo devuelve."""
    id_sesion = str(uuid.uuid4())
    elegir(_crear_sesion_sqlite, _crear_sesion_supabase)(id_sesion, id_usuario)
    return id_sesion


def cerrar_sesion(id_sesion: str) -> None:
    """Marca la sesión como INACTIVA y registra la fecha de cierre."""
    elegir(_cerrar_sesion_sqlite, _cerrar_sesion_supabase)(id_sesion)


# ── Implementación SQLite ─────────────────────────────────────────────────────

def _crear_sesion_sqlite(id_sesion: str, id_usuario: int) -> None:
    with conexion() as conn:
        conn.execute(
            """INSERT INTO sesiones (id_sesion, id_usuario, fecha_inicio, estado)
               VALUES (?, ?, ?, 'ACTIVA')""",
            (id_sesion, id_usuario, ahora_utc()),
        )


def _cerrar_sesion_sqlite(id_sesion: str) -> None:
    with conexion() as conn:
        conn.execute(
            "UPDATE sesiones SET estado = 'INACTIVA', fecha_fin = ? WHERE id_sesion = ?",
            (ahora_utc(), id_sesion),
        )


# ── Implementación Supabase ───────────────────────────────────────────────────

def _crear_sesion_supabase(id_sesion: str, id_usuario: int) -> None:
    from src.database.supabase_conn import get_client
    client = get_client()
    client.table("sesiones").insert({
        "id_sesion": id_sesion,
        "id_usuario": id_usuario,
        "estado": "ACTIVA",
    }).execute()


def _cerrar_sesion_supabase(id_sesion: str) -> None:
    from src.database.supabase_conn import get_client
    client = get_client()
    client.table("sesiones").update({
        "estado": "INACTIVA",
        "fecha_fin": ahora_utc(),
    }).eq("id_sesion", id_sesion).execute()
