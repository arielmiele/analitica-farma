"""
Progreso en los cálculos largos (ST-6, etapa P): avisan su avance sin cambiar resultados ni auditoría.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.modelos import entrenador, explicador, validacion_cruzada


@pytest.fixture
def datos():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"temperatura": rng.normal(20, 3, 100), "presion": rng.normal(100, 10, 100)})
    y = pd.Series(np.where(X["temperatura"] > X["temperatura"].quantile(0.8), "falla", "ok"), name="estado")
    return X, y


@pytest.fixture
def sin_base(monkeypatch):
    monkeypatch.setattr(entrenador, "insertar_benchmarking_modelos", lambda *_: 7)
    monkeypatch.setattr(entrenador, "insertar_historial_ejecucion", lambda **_: 1)
    monkeypatch.setattr(entrenador, "serializar_modelos_benchmarking", lambda resultados, *_: resultados)


def test_el_benchmarking_avisa_antes_de_cada_modelo_y_al_terminar(datos, ids, sin_base):
    X, y = datos
    avisos = []

    entrenador.ejecutar_benchmarking(X, y, al_avanzar=lambda *a: avisos.append(a), **ids)

    nombres = list(entrenador.CLASSIFICATION_MODELS)
    assert [(hecho, total) for hecho, total, _ in avisos] == [(i, len(nombres)) for i in range(len(nombres) + 1)]
    assert avisos[2][2] == f"Entrenando 3 de {len(nombres)}: {nombres[2]}"


def test_el_callback_no_cambia_resultados_ni_auditoria(datos, ids, sin_base, auditoria):
    X, y = datos

    sin = entrenador.ejecutar_benchmarking(X, y, **ids)
    acciones_sin = [r["accion"] for r in auditoria]
    auditoria.clear()
    con = entrenador.ejecutar_benchmarking(X, y, al_avanzar=lambda *_: None, **ids)

    assert [r["accion"] for r in auditoria] == acciones_sin
    assert [m["nombre"] for m in con["modelos_exitosos"]] == [m["nombre"] for m in sin["modelos_exitosos"]]
    assert con["mejor_modelo"]["metricas"]["accuracy"] == sin["mejor_modelo"]["metricas"]["accuracy"]


@pytest.mark.parametrize("filas", [60, 25, 7])  # con lote parcial, exacto y de un solo lote
def test_shap_por_lotes_da_lo_mismo_que_de_una_vez(datos, ids, monkeypatch, filas):
    X, y = datos
    X = X.head(filas)
    modelo = make_pipeline(StandardScaler(), LogisticRegression()).fit(datos[0].to_numpy(), datos[1])
    avisos = []

    monkeypatch.setattr(explicador, "LOTE_FILAS", 25)
    _, por_lotes = explicador.obtener_importancias_shap(modelo, X, al_avanzar=lambda *a: avisos.append(a), **ids)
    monkeypatch.setattr(explicador, "LOTE_FILAS", 10_000)
    _, de_una_vez = explicador.obtener_importancias_shap(modelo, X, **ids)

    np.testing.assert_array_equal(por_lotes.values, de_una_vez.values)
    np.testing.assert_array_equal(por_lotes.base_values, de_una_vez.base_values)
    assert avisos[-1][:2] == (filas, filas)
    assert [h for h, _, _ in avisos] == sorted({min(h, filas) for h in range(25, filas + 25, 25)})


def test_la_validacion_cruzada_avisa_sus_tres_fases_en_orden(datos, ids):
    X, y = datos
    modelo = make_pipeline(StandardScaler(), LogisticRegression()).fit(X.to_numpy(), y)
    benchmarking = {"X_test": X.to_numpy().tolist(), "y_test": y.tolist(), "tipo_problema": "clasificacion"}
    avisos = []

    analisis = validacion_cruzada.generar_analisis_completo_validacion_cruzada(
        {"nombre": "m", "modelo_objeto": modelo, "metricas": {}}, benchmarking,
        al_avanzar=lambda *a: avisos.append(a), **ids,
    )

    assert "error" not in analisis
    assert [(h, t) for h, t, _ in avisos] == [(0, 3), (1, 3), (2, 3), (3, 3)]
