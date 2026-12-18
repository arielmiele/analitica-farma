"""Recomendar: recomendar y seleccionar, con su auditoría."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.modelos import recomendador

PAGINA = str(Path(__file__).parent.parent / "pages" / "Machine Learning" / "08_Recomendar_Modelo.py")


def _modelo(nombre, r2, rmse):
    return {"nombre": nombre, "tiempo_entrenamiento": 0.1,
            "metricas": {"r2": r2, "rmse": rmse, "mae": rmse, "mse": rmse**2}}


RESULTADOS = {
    "tipo_problema": "regresion", "variable_objetivo": "y",
    "modelos_exitosos": [_modelo("Ridge", 0.9, 1.0), _modelo("SVR", 0.2, 3.0)],
    "mejor_modelo": _modelo("Ridge", 0.9, 1.0),
}


@pytest.fixture
def seleccion(monkeypatch):
    elegidos = []

    def guardar(nombre_modelo, comentarios, **_):
        elegidos.append((nombre_modelo, comentarios))
        return {"exito": True, "mensaje": "guardado"}

    monkeypatch.setattr(recomendador, "guardar_modelo_seleccionado", guardar)
    return elegidos


def _pagina():
    pagina = AppTest.from_file(PAGINA, default_timeout=60)
    for clave, valor in {"usuario_id": 7, "id_sesion": "s", "resultados_benchmarking": RESULTADOS}.items():
        pagina.session_state[clave] = valor
    return pagina.run()


def _pulsar(pagina, texto):
    return next(b for b in pagina.button if b.label == texto).click().run()


def _acciones(auditoria):
    return [r["accion"] for r in auditoria if r["entidad"] == "Recomendar_Modelo"]


def test_recomendar_ordena_por_el_criterio_y_audita_una_vez(auditoria):
    pagina = _pagina()
    next(r for r in pagina.radio).set_value("rmse")
    pagina = _pulsar(pagina, "🔍 Obtener recomendación")
    pagina.run()

    assert not pagina.exception
    assert pagina.dataframe[0].value["Modelo"].tolist() == ["Ridge", "SVR"]
    assert pagina.session_state["modelo_recomendado"]["criterio_usado"] == "rmse"
    assert _acciones(auditoria) == ["RECOMENDACION_MODELO"]


def test_seleccionar_el_recomendado_y_uno_alternativo(auditoria, seleccion):
    pagina = _pulsar(_pagina(), "🔍 Obtener recomendación")
    pagina = _pulsar(pagina, "✅ Seleccionar este modelo recomendado")
    next(s for s in pagina.selectbox).set_value("SVR")
    next(t for t in pagina.text_area).set_value("más simple")
    pagina = _pulsar(pagina, "Seleccionar modelo alternativo")

    assert not pagina.exception
    assert seleccion == [("Ridge", "Seleccionado con criterio: r2"), ("SVR", "más simple")]
    assert _acciones(auditoria) == ["RECOMENDACION_MODELO", "SELECCION_MODELO", "SELECCION_MODELO_ALTERNATIVO"]


def test_se_puede_seleccionar_el_mejor_sin_pedir_recomendacion(auditoria, seleccion):
    _pulsar(_pagina(), "✅ Seleccionar este modelo")

    assert [nombre for nombre, _ in seleccion] == ["Ridge"]
    assert _acciones(auditoria) == ["SELECCION_MODELO"]
