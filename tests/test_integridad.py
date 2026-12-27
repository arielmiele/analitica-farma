"""
Modelos guardados: no se deserializa nada cuya firma no coincida.

joblib.load puede ejecutar código, así que cada caso comprueba que ni siquiera se llama.
"""
import base64
import json
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

from src.database import modelos_db, sqlite_conn
from src.database.formatos import a_json
from src.database.init_db import _CREATE_TABLES
from src.modelos import entrenador, modelo_serializer, validacion_cruzada
from src.services import evaluacion, recomendacion


def _guardado(ids):
    modelo = LinearRegression().fit([[0.0], [1.0]], [0.0, 1.0])
    resultados = {"id_dataset": "huella", "modelos_exitosos": [{"nombre": "m", "modelo_objeto": modelo}]}
    return modelo_serializer.serializar_modelos_benchmarking(resultados, **ids)["modelos_exitosos"][0]


def _alterar(modelo, ids, monkeypatch):
    contenido = bytearray(base64.b64decode(modelo["modelo_serializado"]))
    contenido[-1] ^= 1
    modelo["modelo_serializado"] = base64.b64encode(bytes(contenido)).decode()


def _quitar_firma(modelo, ids, monkeypatch):
    del modelo["firma"]


def _cambiar_clave(modelo, ids, monkeypatch):
    monkeypatch.setenv("AUTH_MODEL_KEY", "otra-clave")


def _quitar_clave(modelo, ids, monkeypatch):
    monkeypatch.delenv("AUTH_MODEL_KEY")


@pytest.mark.parametrize(
    "estropear, motivo",
    [
        (_alterar, "no coincide"),
        (_quitar_firma, "no tiene firma"),
        (_cambiar_clave, "no coincide"),
        (_quitar_clave, "model_key"),
    ],
)
def test_un_modelo_que_no_se_puede_verificar_no_se_deserializa(monkeypatch, auditoria, ids, estropear, motivo):
    modelo = _guardado(ids)
    estropear(modelo, ids, monkeypatch)
    cargar = MagicMock()
    monkeypatch.setattr(modelo_serializer.joblib, "load", cargar)

    resultado = modelo_serializer.deserializar_modelos_benchmarking({"modelos_exitosos": [modelo]}, **ids)

    cargar.assert_not_called()
    assert motivo in resultado["modelos_exitosos"][0]["error_carga"]
    assert "modelo_objeto" not in resultado["modelos_exitosos"][0]
    assert "MODELO_NO_VERIFICADO" in [r["accion"] for r in auditoria]


def test_sin_clave_no_se_guarda_el_modelo(monkeypatch, ids):
    monkeypatch.delenv("AUTH_MODEL_KEY")

    modelo = _guardado(ids)

    assert "model_key" in modelo["error_serializacion"]
    assert "modelo_serializado" not in modelo


def test_se_anota_si_se_guardo_con_otra_version_de_scikit_learn(auditoria, ids):
    modelo = _guardado(ids)
    modelo["metadatos"]["version_sklearn"] = "0.0"

    modelo_serializer.deserializar_modelos_benchmarking({"modelos_exitosos": [modelo]}, **ids)

    assert "scikit-learn 0.0" in auditoria[-1]["detalles"]


def test_entrenar_guardar_y_cargar_devuelve_modelos_verificados(ids):
    with sqlite_conn.conexion() as conn:
        conn.executescript(_CREATE_TABLES)
        conn.execute("INSERT INTO usuarios (id, nombre, email, hash_password, fecha_creacion) VALUES (1,'u','u@x','h','f')")
    x = np.arange(40.0)
    X, y = pd.DataFrame({"x": x}), pd.Series(2 * x + 1, name="y")

    entrenador.ejecutar_benchmarking(X, y, tipo_problema="regresion", id_usuario=1, **ids)
    guardado = modelos_db.obtener_ultimo_benchmarking()
    cargados = modelo_serializer.deserializar_modelos_benchmarking(guardado, **ids)["modelos_exitosos"]

    assert cargados and not any("error_carga" in m for m in cargados)
    assert cargados[0]["modelo_objeto"].predict(pd.DataFrame({"x": [10.0]})).shape == (1,)
    huella = modelo_serializer.huella_datos(X, y)
    for modelo in cargados:
        assert modelo["metadatos"]["id_dataset"] == huella
        assert modelo["metadatos"]["version_sklearn"] == sklearn.__version__
        assert modelo["metadatos"]["fecha"].endswith("+00:00")
        assert modelo["metadatos"]["parametros"]
    with sqlite_conn.conexion() as conn:
        assert conn.execute("SELECT id_dataset FROM benchmarking_modelos").fetchone()[0] == huella


@pytest.mark.parametrize("como_supabase", [False, True])
def test_los_faltantes_sobreviven_a_guardar_y_recuperar(ids, monkeypatch, como_supabase):
    guardados = []
    monkeypatch.setattr(entrenador, "insertar_benchmarking_modelos", lambda r, *_: guardados.append(r) or 1)
    monkeypatch.setattr(entrenador, "insertar_historial_ejecucion", lambda **_: 1)
    x = np.arange(60.0)
    X, y = pd.DataFrame({"x": x, "z": np.where(x % 4 == 0, np.nan, x)}), pd.Series(2 * x + 1, name="y")

    entrenador.ejecutar_benchmarking(X, y, tipo_problema="regresion", **ids)
    # Supabase guarda los NaN como null; SQLite los conserva
    vuelta = a_json(guardados[0]) if como_supabase else json.loads(json.dumps(guardados[0], default=str))
    recuperado = modelo_serializer.deserializar_modelos_benchmarking(vuelta, **ids)
    modelo = recuperado["modelos_exitosos"][0]
    datos = evaluacion.datos_de_prueba(recuperado, modelo)
    X_validar, y_validar, _ = validacion_cruzada.datos_para_validar(recuperado)

    assert np.isnan(datos["X_test"]).any() and np.isnan(X_validar).any()
    assert r2_score(datos["y_test"], datos["y_pred"]) == pytest.approx(modelo["metricas"]["r2"])
    assert "error" not in validacion_cruzada.ejecutar_validacion_cruzada_completa(
        modelo["modelo_objeto"], X_validar, y_validar, "regresion", **ids
    )


def test_la_eleccion_guardada_vuelve_con_su_entrenamiento(ids):
    with sqlite_conn.conexion() as conn:
        conn.executescript(_CREATE_TABLES)
        conn.execute("INSERT INTO usuarios (id, nombre, email, hash_password, fecha_creacion) VALUES (1,'u','u@x','h','f')")
    x = np.arange(40.0)
    X, y = pd.DataFrame({"x": x}), pd.Series(2 * x + 1, name="y")
    nuevo = entrenador.ejecutar_benchmarking(
        X, y, tipo_problema="regresion", id_usuario=1, huella_origen="abc", **ids
    )
    elegido = nuevo["modelos_exitosos"][-1]["nombre"]
    opciones = {"usuario": 1, "id_usuario": 1, "id_sesion": "s"}

    recomendacion.seleccionar(nuevo["modelos_exitosos"][0]["nombre"], "", "r2", nuevo, **opciones)
    recomendacion.seleccionar(elegido, "más simple", "elección del usuario", nuevo, **opciones)
    guardado = modelos_db.obtener_ultimo_benchmarking(1)

    assert guardado["id"] == nuevo["id"] and guardado["huella_origen"] == "abc"
    eleccion = recomendacion.eleccion_guardada(guardado, 1)
    assert eleccion["modelo_recomendado"]["nombre"] == elegido  # vale la última
    assert eleccion["criterio_usado"] == "elección del usuario"
    assert recomendacion.eleccion_guardada(guardado, 2) is None
