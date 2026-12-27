"""
Aislamiento común de los tests: nada escribe en una base de datos real.

Los datos son siempre sintéticos.
"""
import pytest
import streamlit as st

from src.config import ajustes
from src.database import auditoria_db, sqlite_conn


@pytest.fixture(autouse=True)
def auditoria(monkeypatch, tmp_path):
    """
    Reemplaza la escritura de auditoría por una lista en memoria.

    No alcanza con DB_BACKEND=sqlite: un test que ejecute app.py carga el secrets.toml
    de la máquina, que tiene prioridad sobre el entorno y podría apuntar a Supabase.
    """
    # La configuración es global al proceso: cada test empieza sin nada cargado
    monkeypatch.setattr(ajustes, "_configurado", {})
    st.cache_resource.clear()  # app.py prepara la base una vez, y cada test usa otra
    monkeypatch.setenv("AUTH_MODEL_KEY", "clave-de-prueba-para-firmar-modelos")
    registros = []
    monkeypatch.setattr(auditoria_db, "registrar_auditoria", lambda **campos: registros.append(campos))
    # Segunda barrera: cualquier otra conexión SQLite cae en una carpeta temporal.
    monkeypatch.setattr(sqlite_conn, "DB_PATH", tmp_path / "test.db")
    return registros


@pytest.fixture
def ids():
    """Argumentos de trazabilidad que piden casi todas las funciones."""
    return {"id_sesion": "sesion-test", "usuario": "usuario-test"}
