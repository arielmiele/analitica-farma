"""
Qué se guarda de cada entrenamiento y de cada reporte, y qué pasa si el guardado falla.
"""
import json
from unittest.mock import MagicMock

import httpx
import numpy as np
import pandas as pd
import pytest
from postgrest import SyncPostgrestClient

from src.database import backend, modelos_db, sqlite_conn, supabase_conn
from src.database.init_db import _CREATE_TABLES
from src.modelos import configurador, entrenador, modelo_serializer
from src.reportes import generador
from src.services import evaluacion

DATOS = {"X_train", "X_test", "y_train", "y_test"}
MODELO = {"modelo_objeto", "modelo_serializado", "firma"}


@pytest.fixture(autouse=True)
def base(monkeypatch):
    """SQLite temporal con un usuario."""
    monkeypatch.setattr(backend, "get_backend", lambda: "sqlite")
    with sqlite_conn.conexion() as conn:
        conn.executescript(_CREATE_TABLES)
        conn.execute("INSERT INTO usuarios (id, nombre, email, hash_password, fecha_creacion) VALUES (1,'u','u@x','h','f')")


def _entrenar(ids, **opciones):
    x = np.arange(40.0)
    return entrenador.ejecutar_benchmarking(
        pd.DataFrame({"x": x}), pd.Series(2 * x + 1, name="y"), tipo_problema="regresion", id_usuario=1,
        **opciones, **ids,
    )


def _leer(consulta):
    with sqlite_conn.conexion() as conn:
        return dict(conn.execute(consulta).fetchone())


def _claves(valor):
    """Todas las claves de un JSON, a cualquier profundidad."""
    if isinstance(valor, dict):
        return set(valor).union(*map(_claves, valor.values()))
    if isinstance(valor, list):
        return set().union(*map(_claves, valor))
    return set()


# ── Guardar menos ────────────────────────────────────────────────────────────

def test_el_mejor_modelo_se_guarda_una_sola_vez_y_vuelve_cargado(ids):
    en_sesion = _entrenar(ids)
    guardado = modelos_db.obtener_ultimo_benchmarking(1)

    assert not _claves(guardado["mejor_modelo"]) & MODELO
    assert guardado["mejor_modelo"]["metricas"] == en_sesion["mejor_modelo"]["metricas"]
    assert all(m["modelo_serializado"] for m in guardado["modelos_exitosos"])
    assert en_sesion["mejor_modelo"] is en_sesion["modelos_exitosos"][0]  # lo de la sesión no se recorta

    cargado = modelo_serializer.deserializar_modelos_benchmarking(guardado, **ids)
    assert cargado["mejor_modelo"] is cargado["modelos_exitosos"][0]
    assert cargado["mejor_modelo"]["modelo_objeto"].predict([[10.0]]).shape == (1,)


def test_un_guardado_con_el_mejor_modelo_repetido_se_sigue_cargando(ids, auditoria):
    _entrenar(ids)
    anterior = modelos_db.obtener_ultimo_benchmarking(1)
    anterior["mejor_modelo"] = dict(anterior["modelos_exitosos"][0])
    auditoria.clear()

    cargado = modelo_serializer.deserializar_modelos_benchmarking(anterior, **ids)

    assert "modelo_objeto" in cargado["mejor_modelo"]
    cargas = [r for r in auditoria if r["accion"] == "DESERIALIZACION_MODELO_OK"]
    assert len(cargas) == len(cargado["modelos_exitosos"])


def test_supabase_devuelve_solo_el_id_del_entrenamiento(monkeypatch):
    pedidos = []

    def servidor(pedido):
        pedidos.append(pedido)
        return httpx.Response(201, json=[{"id": 5}])

    # El cliente real con un servidor falso: lo que importa es qué petición arma
    cliente = SyncPostgrestClient(
        "http://servidor", http_client=httpx.Client(base_url="http://servidor", transport=httpx.MockTransport(servidor))
    )
    monkeypatch.setattr(backend, "get_backend", lambda: "supabase")
    monkeypatch.setattr(supabase_conn, "get_client", lambda: cliente)

    assert modelos_db.insertar_benchmarking_modelos({"tipo_problema": "regresion"}, 1, "s", "u") == 5
    assert (pedidos[0].method, pedidos[0].url.params["select"]) == ("POST", "id")
    assert "return=representation" in pedidos[0].headers["Prefer"]


def test_el_reporte_guarda_su_entrenamiento_sin_copiar_datos_ni_modelos(ids):
    resultados = _entrenar(ids)
    elegido = {"modelo_recomendado": resultados["modelos_exitosos"][0], "criterio_usado": "r2"}

    generador.guardar_reporte_local(
        nombre_archivo="r.pdf", tipo="PDF", usuario=1, id_sesion="s",
        id_benchmarking=resultados["id"], id_dataset="lotes.csv",
        resultados={"benchmarking": resultados, "modelo_seleccionado": elegido},
    )

    fila = _leer("SELECT id_benchmarking, contenido FROM reportes")
    contenido = json.loads(fila["contenido"])
    assert fila["id_benchmarking"] == resultados["id"]
    assert not _claves(contenido) & (DATOS | MODELO)
    assert contenido["modelo_seleccionado"]["modelo_recomendado"]["metricas"] == elegido["modelo_recomendado"]["metricas"]
    assert DATOS <= set(resultados) and "modelo_serializado" in resultados["modelos_exitosos"][0]


# ── Si no se puede guardar ───────────────────────────────────────────────────

def test_si_falla_el_guardado_el_entrenamiento_sigue_con_un_aviso(monkeypatch, ids, auditoria):
    monkeypatch.setattr(entrenador, "insertar_benchmarking_modelos", MagicMock(side_effect=OSError("tardó demasiado")))

    resultados = _entrenar(ids)

    assert "id" not in resultados
    assert any("tardó demasiado" in a and "sesión" in a for a in resultados["avisos"])
    acciones = [r["accion"] for r in auditoria]
    assert "ERROR_GUARDAR_BENCHMARKING" in acciones and "GUARDAR_BENCHMARKING" not in acciones
    cargados, _ = evaluacion.cargar_modelos(resultados, ids["usuario"], ids["id_sesion"])
    assert all("modelo_objeto" in m for m in cargados["modelos_exitosos"])


# ── Trazabilidad ─────────────────────────────────────────────────────────────

def test_el_historial_guarda_el_archivo_y_la_duracion(ids):
    _entrenar(ids, nombre_dataset="lotes.csv")

    fila = modelos_db.obtener_historial_ejecuciones(1)[0]
    assert (fila["dataset_nombre"], fila["variable_objetivo"]) == ("lotes.csv", "y")
    assert fila["duracion_segundos"] > 0


def test_un_entrenamiento_abierto_por_id_conserva_su_id(monkeypatch, ids):
    nuevo = _entrenar(ids)
    assert modelos_db.obtener_benchmarking_por_id(nuevo["id"])["id"] == nuevo["id"]

    respuesta = MagicMock(data=[{"resultados_completos": {"variable_objetivo": "y"}}])
    cliente = MagicMock()
    cliente.table().select().eq().limit().execute.return_value = respuesta
    monkeypatch.setattr(backend, "get_backend", lambda: "supabase")
    monkeypatch.setattr(supabase_conn, "get_client", lambda: cliente)
    assert modelos_db.obtener_benchmarking_por_id(9) == {"variable_objetivo": "y", "id": 9}


def test_la_auditoria_del_guardado_no_nombra_el_backend(ids, auditoria):
    nuevo = _entrenar(ids)
    configurador.guardar_configuracion_modelo({"tipo_problema": "regresion"}, id_usuario=1, **ids)

    detalles = {r["accion"]: r["detalles"] for r in auditoria}
    assert f"con ID {nuevo['id']}" in detalles["GUARDAR_BENCHMARKING"]
    assert not [d for d in detalles.values() if "sqlite" in d.lower()]
