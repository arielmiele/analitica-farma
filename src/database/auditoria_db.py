"""
Operaciones de escritura en la tabla auditoria.
Soporta SQLite (local) y Supabase (cloud) según DB_BACKEND.
"""
from typing import Optional
from src.database.backend import elegir
from src.database.sqlite_conn import conexion
from src.database.formatos import ahora_utc


def registrar_auditoria(
    usuario: str,
    accion: str,
    entidad: str,
    id_entidad: str,
    detalles: str,
    id_sesion: Optional[str] = None,
) -> None:
    """Inserta un registro de auditoría. Los errores los maneja log_audit."""
    # La fecha se genera acá para que los dos backends guarden el mismo formato
    elegir(_registrar_auditoria_sqlite, _registrar_auditoria_supabase)(
        usuario, accion, entidad, id_entidad, detalles, ahora_utc(), id_sesion
    )


# ── Implementación SQLite ─────────────────────────────────────────────────────

def _registrar_auditoria_sqlite(usuario, accion, entidad, id_entidad, detalles, fecha, id_sesion):
    with conexion() as conn:
        conn.execute(
            """INSERT INTO auditoria (usuario, accion, entidad, id_entidad, detalles, fecha, id_sesion)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                str(usuario), str(accion), str(entidad), str(id_entidad), str(detalles),
                fecha,
                str(id_sesion) if id_sesion else None,
            ),
        )


# ── Implementación Supabase ───────────────────────────────────────────────────

def _registrar_auditoria_supabase(usuario, accion, entidad, id_entidad, detalles, fecha, id_sesion):
    from src.database.supabase_conn import get_client
    client = get_client()
    client.table("auditoria").insert({
        "usuario": str(usuario),
        "accion": str(accion),
        "entidad": str(entidad),
        "id_entidad": str(id_entidad),
        "detalles": str(detalles),
        "fecha": fecha,
        "id_sesion": str(id_sesion) if id_sesion else None,
    }).execute()
