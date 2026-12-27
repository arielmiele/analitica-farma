"""Contrato de log_audit: cada valor en su columna y argumentos siempre por nombre."""
import ast
import re
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from sklearn.linear_model import LinearRegression

from src.audit.logger import log_audit
from src.database import auditoria_db, backend, sqlite_conn, supabase_conn
from src.database.init_db import _CREATE_TABLES
from src.modelos.modelo_serializer import serializar_modelo

# Se toma al importar, antes de que la fixture de conftest la reemplace.
REGISTRAR_REAL = auditoria_db.registrar_auditoria

RAIZ = Path(__file__).parent.parent
OBLIGATORIOS = {"usuario", "accion", "entidad", "id_entidad", "detalles"}
EVENTO = {"usuario": "usuario-7", "accion": "PRUEBA", "entidad": "tests", "id_entidad": "objeto-1", "detalles": "detalle"}


@pytest.fixture
def base_temporal(monkeypatch):
    """Escritura real de auditoría sobre el SQLite temporal que prepara conftest."""
    monkeypatch.setattr(auditoria_db, "registrar_auditoria", REGISTRAR_REAL)
    monkeypatch.setattr(backend, "get_backend", lambda: "sqlite")
    conn = sqlite_conn.get_connection()
    conn.executescript(_CREATE_TABLES)
    yield conn
    conn.close()


def test_serializar_un_modelo_deja_cada_valor_en_su_columna(base_temporal):
    serializar_modelo(LinearRegression(), id_sesion="sesion-123", usuario="usuario-7")

    filas = base_temporal.execute("SELECT * FROM auditoria").fetchall()

    assert len(filas) == 1
    fila = dict(filas[0])
    assert fila["usuario"] == "usuario-7"
    assert fila["id_sesion"] == "sesion-123"
    assert fila["accion"] == "SERIALIZACION_MODELO_OK"
    assert fila["entidad"] == "modelo_serializer"
    assert fila["id_entidad"] == "LinearRegression"
    assert fila["detalles"].startswith("Modelo serializado correctamente")


def test_si_la_escritura_falla_el_evento_queda_en_el_log_y_no_se_lanza(base_temporal, caplog):
    base_temporal.execute("DROP TABLE auditoria")

    log_audit(id_sesion="sesion-123", **EVENTO)

    registro = caplog.records[-1]
    assert registro.levelname == "ERROR"
    assert all(valor in registro.getMessage() for valor in [*EVENTO.values(), "sesion-123"])
    assert registro.exc_info[0] is sqlite3.OperationalError


def test_los_dos_backends_guardan_la_fecha_en_utc_con_el_mismo_formato(base_temporal, monkeypatch):
    log_audit(**EVENTO)
    en_sqlite = base_temporal.execute("SELECT fecha FROM auditoria").fetchone()["fecha"]

    cliente = MagicMock()
    monkeypatch.setattr(backend, "get_backend", lambda: "supabase")
    monkeypatch.setattr(supabase_conn, "get_client", lambda: cliente)
    log_audit(**EVENTO)
    en_supabase = cliente.table.return_value.insert.call_args.args[0]["fecha"]

    for fecha in (en_sqlite, en_supabase):
        assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00", fecha)
        assert datetime.fromisoformat(fecha).utcoffset() == timedelta(0)


@pytest.mark.parametrize("sentencia", ["UPDATE auditoria SET usuario = 'otro'", "DELETE FROM auditoria"])
def test_la_auditoria_no_se_puede_modificar_ni_borrar(base_temporal, sentencia):
    log_audit(**EVENTO)

    with pytest.raises(sqlite3.IntegrityError, match="solo admite altas"):
        base_temporal.execute(sentencia)

    assert [f["usuario"] for f in base_temporal.execute("SELECT usuario FROM auditoria")] == ["usuario-7"]


def test_log_audit_rechaza_argumentos_posicionales(auditoria):
    with pytest.raises(TypeError):
        log_audit("sesion", "usuario", "ACCION", "modulo", "mensaje")

    assert auditoria == []


def _llamadas_a_log_audit():
    archivos = [RAIZ / "app.py", *(RAIZ / "src").rglob("*.py"), *(RAIZ / "pages").rglob("*.py")]
    for archivo in archivos:
        for nodo in ast.walk(ast.parse(archivo.read_text(encoding="utf-8-sig"))):
            if isinstance(nodo, ast.Call) and getattr(nodo.func, "id", getattr(nodo.func, "attr", None)) == "log_audit":
                yield f"{archivo.relative_to(RAIZ).as_posix()}:{nodo.lineno}", nodo


def test_ninguna_llamada_del_proyecto_es_posicional_ni_incompleta():
    """
    Revisa el código sin ejecutarlo: muchas llamadas están en caminos de error
    que los tests no recorren y solo fallarían en producción.
    """
    llamadas = list(_llamadas_a_log_audit())
    invalidas = [
        lugar
        for lugar, nodo in llamadas
        if nodo.args or not OBLIGATORIOS <= {k.arg for k in nodo.keywords}
    ]

    assert llamadas
    assert invalidas == []


def test_toda_auditoria_dice_quien_y_en_que_sesion():
    """Un usuario fijo o una sesión sin pasar dejan filas que no se pueden atribuir a nadie."""
    raiz = Path(__file__).parent.parent
    fallas = []
    for archivo in [raiz / "app.py", *(raiz / "src").rglob("*.py"), *(raiz / "pages").rglob("*.py")]:
        for nodo in ast.walk(ast.parse(archivo.read_text(encoding="utf-8-sig"))):
            if not (isinstance(nodo, ast.Call) and getattr(nodo.func, "id", "") == "log_audit"):
                continue
            argumentos = {k.arg: k.value for k in nodo.keywords}
            usuario = argumentos.get("usuario")
            fijo = isinstance(usuario, ast.Constant) and usuario.value == "sistema"
            if fijo or "id_sesion" not in argumentos:
                fallas.append(f"{archivo.relative_to(raiz).as_posix()}:{nodo.lineno}")

    assert fallas == []
