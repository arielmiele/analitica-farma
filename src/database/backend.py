"""
Selector de backend de base de datos: 'sqlite' (local, por defecto) o 'supabase' (cloud).

Se configura con DB_BACKEND, en la sección [general] de secrets.toml o como variable de entorno.
Es el único lugar que decide: cada módulo de src/database/ escribe sus dos implementaciones,
con los mismos argumentos, y le pide a elegir() la que corresponde.
"""
from typing import Callable

from src.config import ajustes


def get_backend() -> str:
    """Devuelve el backend activo."""
    return ajustes.backend()


def elegir(sqlite: Callable, supabase: Callable) -> Callable:
    """Devuelve la implementación del backend activo."""
    return supabase if get_backend() == "supabase" else sqlite
