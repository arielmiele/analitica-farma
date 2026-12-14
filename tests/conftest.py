"""
Aislamiento común de los tests: nada escribe en una base de datos real.

Los datos son siempre sintéticos.
"""
import pytest

from src.database import auditoria_db, sqlite_conn


@pytest.fixture(autouse=True)
def auditoria(monkeypatch, tmp_path):
    """
    Reemplaza la escritura de auditoría por una lista en memoria.

    No alcanza con DB_BACKEND=sqlite: st.secrets tiene prioridad sobre la variable
    de entorno y podría apuntar los tests a Supabase.
    """
    registros = []
    monkeypatch.setattr(auditoria_db, "registrar_auditoria", lambda **campos: registros.append(campos))
    # Segunda barrera: cualquier otra conexión SQLite cae en una carpeta temporal.
    monkeypatch.setattr(sqlite_conn, "DB_PATH", tmp_path / "test.db")
    return registros


@pytest.fixture
def ids():
    """Argumentos de trazabilidad que piden casi todas las funciones."""
    return {"id_sesion": "sesion-test", "usuario": "usuario-test"}
