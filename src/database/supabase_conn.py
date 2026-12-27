"""
Conexión centralizada a Supabase (REST API via supabase-py).
Se activa cuando DB_BACKEND=supabase.

Las credenciales salen de src/config/ajustes.py:
- SUPABASE_URL
- SUPABASE_KEY (clave secreta, sb_secret_...: no pasa por RLS, así que nunca sale del servidor)
"""
from functools import lru_cache

from src.config import ajustes


@lru_cache(maxsize=1)
def get_client():
    """Devuelve un cliente Supabase singleton."""
    from supabase import create_client

    url, key = ajustes.supabase_credenciales()
    if not url or not key:
        raise RuntimeError(
            "Supabase no configurado. Definir SUPABASE_URL y SUPABASE_KEY "
            "en secrets.toml o como variables de entorno."
        )

    return create_client(url, key)


def get_storage():
    """Devuelve el cliente de Storage de Supabase para manejar archivos (datasets)."""
    client = get_client()
    return client.storage
