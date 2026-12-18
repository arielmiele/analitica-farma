"""
Módulo de base de datos para Analítica Farma.
Soporta SQLite (local) y Supabase (cloud) según DB_BACKEND.
"""
from src.database.init_db import init_db

__all__ = ["init_db"]
