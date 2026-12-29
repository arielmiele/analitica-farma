"""
Capa de datos: los dos backends tienen el mismo esquema y las mismas operaciones.

SQLite corre de verdad sobre un archivo temporal. Supabase se reemplaza por un doble que
comprueba lo que se le pide contra schema_supabase.sql; no detecta problemas del servidor real.
"""
import json
import re
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.database import (
    backend,
    modelos_db,
    reportes_db,
    sesiones_db,
    sqlite_conn,
    supabase_conn,
    usuarios_db,
)
from src.database.init_db import _CREATE_TABLES, init_db

RAIZ = Path(__file__).parent.parent

RESULTADOS = {
    "tipo_problema": "regresion",
    "variable_objetivo": "y",
    "mejor_modelo": {"nombre": "lineal", "metricas": {"r2": 0.9}},
    "modelos_exitosos": [{"nombre": "lineal"}],
    "regla_orden": {"metrica": "r2", "etiqueta": "R² (validación cruzada)", "valor": 0.8},
    "modelos_fallidos": [],
    "total_modelos": 1,
    # Lo que no es JSON y aun así tiene que poder guardarse
    "extra": {"cuando": datetime(2026, 1, 1), "sin_dato": float("nan")},
}


# ── Esquemas ─────────────────────────────────────────────────────────────────

def _esquema_sqlite():
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(_CREATE_TABLES)
        tablas = [f[0] for f in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        )]
        return {t: {c[1] for c in conn.execute(f"PRAGMA table_info({t})")} for t in tablas}
    finally:
        conn.close()


def _esquema_supabase():
    sql = (RAIZ / "src" / "database" / "schema_supabase.sql").read_text(encoding="utf-8")
    bloques = re.findall(r"CREATE TABLE IF NOT EXISTS (\w+) \((.*?)\n\);", sql, re.S)
    return {tabla: set(re.findall(r"^ {4}(\w+)", cuerpo, re.M)) for tabla, cuerpo in bloques}


def test_los_dos_esquemas_tienen_las_mismas_tablas_y_columnas():
    assert len(_esquema_sqlite()) == 9
    assert _esquema_supabase() == _esquema_sqlite()


def test_todas_las_tablas_de_supabase_tienen_rls():
    sql = (RAIZ / "src" / "database" / "schema_supabase.sql").read_text(encoding="utf-8")
    con_rls = set(re.findall(r"^ALTER TABLE (\w+) ENABLE ROW LEVEL SECURITY;", sql, re.M))

    assert con_rls == set(_esquema_supabase())


# ── Doble de Supabase ────────────────────────────────────────────────────────

class _Consulta:
    def __init__(self, cliente, tabla):
        self.cliente, self.tabla = cliente, tabla
        self.columnas = _esquema_supabase()[tabla]

    def _comprobar(self, *columnas):
        assert set(columnas) <= self.columnas, f"{self.tabla}: {set(columnas) - self.columnas}"
        return self

    def select(self, columnas, **_):
        return self if columnas == "*" else self._comprobar(*[c.strip() for c in columnas.split(",")])

    def insert(self, fila):
        json.dumps(fila, allow_nan=False)  # el cliente real lo envía como JSON
        self.cliente.escrituras.append((self.tabla, fila))
        return self._comprobar(*fila)

    update = insert

    def eq(self, columna, _valor):
        return self._comprobar(columna)

    def order(self, columna, **_):
        return self._comprobar(columna)

    def limit(self, _):
        return self

    def execute(self):
        return SimpleNamespace(data=list(self.cliente.filas), count=len(self.cliente.filas))


class _Cliente:
    def __init__(self):
        self.escrituras, self.filas = [], []

    def table(self, tabla):
        return _Consulta(self, tabla)


# ── Las mismas operaciones en los dos backends ───────────────────────────────

def _operaciones():
    reportes_db.guardar_reporte("r.pdf", "PDF", 1, "s", None, "d", RESULTADOS)
    modelos_db.insertar_benchmarking_modelos(RESULTADOS, 1, "s", "u")
    modelos_db.insertar_historial_ejecucion(RESULTADOS, 1, "s", "d")
    modelos_db.guardar_configuracion_modelo({"tipo_problema": "regresion"}, 1, "s", "u")
    modelos_db.guardar_seleccion_modelo(1, "lineal", "r2", "", 1, "s")


def test_sqlite_guarda_y_devuelve_lo_de_cada_operacion(monkeypatch):
    monkeypatch.setattr(backend, "get_backend", lambda: "sqlite")
    init_db(lambda: "clave-de-prueba")

    admin = usuarios_db.obtener_usuario_por_email("  ADMIN@analitica-farma.com ")
    assert admin["rol"] == "admin"
    assert admin["email"] in usuarios_db.cargar_credentials_para_auth()["usernames"]

    id_sesion = sesiones_db.crear_sesion(admin["id"])
    sesiones_db.cerrar_sesion(id_sesion)
    _operaciones()

    assert modelos_db.obtener_ultimo_benchmarking(1)["mejor_modelo"]["nombre"] == "lineal"
    assert modelos_db.obtener_benchmarking_por_id(1)["variable_objetivo"] == "y"
    assert modelos_db.listar_benchmarkings(5, 1)[0]["mejor_modelo"] == "lineal"
    fila = modelos_db.obtener_historial_ejecuciones(1)[0]
    assert (fila["metrica_nombre"], fila["metrica_valor"]) == ("R² (validación cruzada)", 0.8)  # no la de prueba
    assert modelos_db.obtener_ultima_seleccion(1, 1) == {"modelo": "lineal", "criterio": "r2"}
    assert modelos_db.obtener_ultima_seleccion(1, 2) is None

    with sqlite_conn.conexion() as conn:
        sesion = dict(conn.execute("SELECT * FROM sesiones").fetchone())
        for tabla in ("reportes", "configuraciones_modelo"):
            assert conn.execute(f"SELECT COUNT(*) FROM {tabla}").fetchone()[0] == 1
    assert sesion["estado"] == "INACTIVA"
    for fecha in (sesion["fecha_inicio"], sesion["fecha_fin"]):
        assert datetime.fromisoformat(fecha).utcoffset() == timedelta(0)


def test_supabase_recibe_columnas_del_esquema_y_datos_validos(monkeypatch):
    cliente = _Cliente()
    monkeypatch.setattr(backend, "get_backend", lambda: "supabase")
    monkeypatch.setattr(supabase_conn, "get_client", lambda: cliente)

    init_db(lambda: "clave-de-prueba")
    sesiones_db.cerrar_sesion(sesiones_db.crear_sesion(1))
    _operaciones()

    assert [tabla for tabla, _ in cliente.escrituras] == [
        "usuarios", "sesiones", "sesiones", "reportes",
        "benchmarking_modelos", "historial_ejecuciones", "configuraciones_modelo", "selecciones_modelo",
    ]
    reporte = dict(cliente.escrituras)["reportes"]["contenido"]
    assert reporte["extra"] == {"cuando": "2026-01-01 00:00:00", "sin_dato": None}

    cliente.filas = [{"id": 3, "resultados_completos": {"mejor_modelo": None}}]
    usuarios_db.obtener_usuario_por_email("a@b.c")
    assert modelos_db.obtener_ultimo_benchmarking(1) == {"mejor_modelo": None, "id": 3}
    modelos_db.obtener_benchmarking_por_id(1)
    modelos_db.listar_benchmarkings(5, 1)
    modelos_db.obtener_historial_ejecuciones(1)
    modelos_db.obtener_ultima_seleccion(3, 1)


def test_una_escritura_que_falla_no_deja_nada_a_medias():
    with pytest.raises(sqlite3.OperationalError), sqlite_conn.conexion() as conn:
        conn.execute("CREATE TABLE t (a)")
        conn.execute("INSERT INTO t VALUES (1)")
        conn.execute("INSERT INTO no_existe VALUES (1)")

    with sqlite_conn.conexion() as otra:
        assert otra.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 0


def test_solo_la_capa_de_datos_conoce_el_backend_y_las_conexiones():
    for archivo in [RAIZ / "app.py", *(RAIZ / "src").rglob("*.py"), *(RAIZ / "pages").rglob("*.py")]:
        codigo = archivo.read_text(encoding="utf-8-sig")
        if archivo.name != "backend.py":
            assert "get_backend" not in codigo, archivo
        if "database" not in archivo.parts:
            assert not re.search(r"sqlite3\.connect|get_connection|sqlite_conn", codigo), archivo
