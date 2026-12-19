"""Evaluar Modelos: sin predicciones inventadas y sin auditoría repetida."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from streamlit.testing.v1 import AppTest

from src.modelos import entrenador, modelo_serializer
from src.services import evaluacion

PAGINA = str(Path(__file__).parent.parent / "pages" / "Machine Learning" / "06_Evaluar_Modelos.py")


@pytest.fixture(autouse=True)
def sin_historial(monkeypatch):
    monkeypatch.setattr(evaluacion.modelos_db, "obtener_historial_ejecuciones", lambda **_: [])


def _resultados(tipo):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 2))
    if tipo == "clasificacion":
        y = (X[:, 0] > 0).astype(int)
        estimador = LogisticRegression().fit(X, y)
        metricas = dict.fromkeys(["accuracy", "precision", "recall", "f1"], 0.9)
    else:
        y = X @ [2.0, 1.0] + rng.normal(size=40)
        estimador = LinearRegression().fit(X, y)
        metricas = dict.fromkeys(["r2", "mse", "rmse", "mae"], 0.9)
    modelo = {"nombre": "m", "modelo_objeto": estimador, "tiempo_entrenamiento": 0.1,
              "metricas": {**metricas, "cv_score_media": 0.9, "cv_score_std": 0.1}}
    return {"tipo_problema": tipo, "variable_objetivo": "y", "timestamp": "2026-01-01",
            "modelos_exitosos": [modelo], "modelos_fallidos": [], "mejor_modelo": modelo,
            "X_test": X.tolist(), "y_test": y.tolist()}


def _pagina(resultados=None):
    pagina = AppTest.from_file(PAGINA, default_timeout=60)
    pagina.session_state["usuario_id"] = 7
    pagina.session_state["id_sesion"] = "s"
    if resultados:
        pagina.session_state["resultados_benchmarking"] = resultados
    return pagina.run()


@pytest.mark.parametrize("tipo, graficos", [("clasificacion", 5), ("regresion", 4)])
def test_se_dibuja_todo_y_al_redibujar_no_se_repite_la_auditoria(auditoria, tipo, graficos):
    pagina = _pagina(_resultados(tipo))

    assert not pagina.exception and not pagina.error
    assert len(pagina.get("image")) == graficos
    assert [r["accion"] for r in auditoria].count("EVALUAR_MODELO") == 1
    assert not [r["accion"] for r in auditoria if r["accion"].startswith("ERROR")]

    auditoria.clear()
    pagina.run()

    assert auditoria == []


@pytest.mark.parametrize("tipo", ["clasificacion", "regresion"])
def test_sin_modelo_no_se_inventan_predicciones(tipo):
    resultados = _resultados(tipo)
    del resultados["modelos_exitosos"][0]["modelo_objeto"]

    pagina = _pagina(resultados)

    assert not pagina.exception
    assert len(pagina.get("image")) == 1  # solo las métricas guardadas
    assert not pagina.tabs
    assert any("no se muestran gráficos" in w.value for w in pagina.warning)


def test_listar_los_modelos_no_los_carga(monkeypatch, auditoria):
    guardado = {"modelos_exitosos": [{"nombre": "m", "modelo_serializado": "x", "tiene_modelo_objeto": True}]}
    monkeypatch.setattr(entrenador, "obtener_ultimo_benchmarking", lambda **_: guardado)
    monkeypatch.setattr(modelo_serializer, "deserializar_modelo", lambda *_, **__: pytest.fail("no debe cargar"))

    assert list(entrenador.cargar_modelo_entrenado(listar=True)) == ["m"]
    assert auditoria == []


def test_solo_se_listan_los_benchmarkings_del_usuario(monkeypatch):
    recibido = {}
    monkeypatch.setattr(evaluacion.evaluador, "listar_benchmarkings",
                        lambda limite, id_usuario: recibido.update(id_usuario=id_usuario) or [])

    pagina = _pagina()

    assert recibido == {"id_usuario": 7}
    assert any("No hay benchmarkings previos" in i.value for i in pagina.info)


def test_redibujar_explicar_modelo_no_vuelve_a_cargar_modelos(monkeypatch, auditoria):
    guardado = {"modelos_exitosos": [{"nombre": "m", "modelo_serializado": "x", "tiene_modelo_objeto": True}]}
    monkeypatch.setattr(entrenador, "obtener_ultimo_benchmarking", lambda **_: guardado)
    pagina = AppTest.from_file(PAGINA.replace("06_Evaluar_Modelos", "09_Explicar_Modelo"), default_timeout=60)
    pagina.session_state["usuario_id"] = 7
    pagina.session_state["df"] = pd.DataFrame({"a": [1, 2], "y": [0, 1]})
    pagina.session_state["variable_objetivo"] = "y"
    pagina.session_state["modelo_recomendado"] = {"modelo_recomendado": {"nombre": "m"}}
    pagina.run()
    auditoria.clear()

    pagina.run()

    assert not pagina.exception
    assert [r["accion"] for r in auditoria] == ["ACCESO_PAGINA"]  # hallazgo pendiente: el acceso se repite
