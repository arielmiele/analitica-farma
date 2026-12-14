"""
Selector de backend de base de datos: 'sqlite' (local, por defecto) o 'supabase' (cloud).

Se configura con DB_BACKEND, en la sección [general] de secrets.toml o como variable de entorno.
"""
from src.config import ajustes


def get_backend() -> str:
    """Devuelve el backend activo."""
    return ajustes.backend()
