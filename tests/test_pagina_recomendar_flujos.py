"""Recomendar: recomendar y seleccionar, con su auditoría."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.database import modelos_db

PAGINA = str(Path(__file__).parent.parent / "pages" / "Machine Learning" / "08_Recomendar_Modelo.py")


def _modelo(nombre, r2, rmse):
    return {"nombre": nombre, "tiempo_entrenamiento": 0.1,
            "metricas": {"r2": r2, "rmse": rmse, "mae": rmse, "mse": rmse**2},
            "puntajes_cv": {"r2": {"media": r2, "std": 0.1}, "rmse": {"media": rmse, "std": 0.1},
                            "mae": {"media": rmse, "std": 0.1}}}


RESULTADOS = {
    "tipo_problema": "regresion", "variable_objetivo": "y",
    "modelos_exitosos": [_modelo("Ridge", 0.9, 1.0), _modelo("SVR", 0.2, 3.0)],
    "mejor_modelo": _modelo("Ridge", 0.9, 1.0),
    "metrica_cv": "r2", "regla_orden": {"metrica": "r2", "etiqueta": "R² (validación cruzada)", "valor": 0.9},
}


@pytest.fixture
def seleccion(monkeypatch):
    elegidos = []

    def guardar(id_benchmarking, modelo, criterio, comentarios, id_usuario, id_sesion):
        elegidos.append((modelo, comentarios))

    monkeypatch.setattr(modelos_db, "guardar_seleccion_modelo", guardar)
    return elegidos


def _pagina():
    pagina = AppTest.from_file(PAGINA, default_timeout=60)
    for clave, valor in {"usuario_id": 7, "id_sesion": "s", "resultados_benchmarking": RESULTADOS}.items():
        pagina.session_state[clave] = valor
    return pagina.run()


def _pulsar(pagina, texto):
    return next(b for b in pagina.button if b.label == texto).click().run()


def _elegir_otro(pagina):
    return pagina.radio(key="decision_modelo").set_value("otro").run()


def _acciones(auditoria):
    return [r["accion"] for r in auditoria if r["entidad"] == "Recomendar_Modelo"]


def test_recomendar_ordena_por_el_criterio_y_audita_una_vez(auditoria):
    pagina = _pagina()
    pagina.radio[0].set_value("rmse")
    pagina = _pulsar(pagina, "Obtener recomendación")
    pagina.run()

    assert not pagina.exception
    assert pagina.dataframe[0].value["Modelo"].tolist() == ["Ridge", "SVR"]
    assert pagina.session_state["modelo_recomendado"]["criterio_usado"] == "RMSE (validación cruzada)"
    assert _acciones(auditoria) == ["RECOMENDACION_MODELO"]


def test_seleccionar_el_recomendado_y_uno_alternativo(auditoria, seleccion):
    pagina = _pulsar(_pagina(), "Obtener recomendación")
    pagina = _pulsar(pagina, "Confirmar Ridge")
    pagina = _elegir_otro(pagina)
    pagina.text_area[0].set_value("más simple")
    pagina = _pulsar(pagina, "Confirmar SVR")

    assert not pagina.exception
    assert seleccion == [("Ridge", "Seleccionado con criterio: R² (validación cruzada)"), ("SVR", "más simple")]
    assert _acciones(auditoria) == ["RECOMENDACION_MODELO", "SELECCION_MODELO", "SELECCION_MODELO_ALTERNATIVO"]


def test_otro_modelo_sin_motivo_no_se_registra(auditoria, seleccion):
    pagina = _elegir_otro(_pulsar(_pagina(), "Obtener recomendación"))
    assert pagina.selectbox[0].options == ["SVR"]  # el recomendado no se ofrece como cambio
    pagina.text_area[0].set_value("   ")
    pagina = _pulsar(pagina, "Confirmar SVR")

    assert any("motivo del cambio" in e.value for e in pagina.error)
    assert seleccion == []
    assert _acciones(auditoria) == ["RECOMENDACION_MODELO"]


def test_se_puede_seleccionar_el_mejor_sin_pedir_recomendacion(auditoria, seleccion):
    _pulsar(_pagina(), "Usar este modelo")

    assert [nombre for nombre, _ in seleccion] == ["Ridge"]
    assert _acciones(auditoria) == ["SELECCION_MODELO"]


def test_recomendar_y_elegir_dejan_una_sola_fila_cada_uno(auditoria, seleccion):
    _pulsar(_pulsar(_pagina(), "Obtener recomendación"), "Confirmar Ridge")

    filas = [r for r in auditoria if r["accion"] in ("RECOMENDACION_MODELO", "SELECCION_MODELO")]
    assert [(r["accion"], r["id_entidad"], r["usuario"], r["id_sesion"]) for r in filas] == [
        ("RECOMENDACION_MODELO", "Ridge", "7", "s"), ("SELECCION_MODELO", "Ridge", "7", "s"),
    ]


def _linea_del_elegido(pagina):
    return [i.value for i in pagina.info if i.value.startswith("Modelo elegido")]


def test_la_pagina_dice_cual_es_el_elegido_aunque_muestre_el_mejor():
    pagina = _pagina()
    assert not _linea_del_elegido(pagina)

    pagina.session_state["modelo_elegido"] = {
        "modelo_recomendado": _modelo("SVR", 0.2, 3.0), "criterio_usado": "elección del usuario",
    }
    pagina.run()

    assert _linea_del_elegido(pagina) == ["Modelo elegido: **SVR** · criterio: elección del usuario"]


def test_la_linea_del_elegido_no_queda_atrasada_al_cambiar_de_criterio(seleccion):
    pagina = _pulsar(_pagina(), "Usar este modelo")  # el mejor: mismo nombre que el recomendado
    pagina = _pulsar(_pulsar(pagina, "Obtener recomendación"), "Confirmar Ridge")

    assert _linea_del_elegido(pagina) == ["Modelo elegido: **Ridge** · criterio: R² (validación cruzada)"]


def test_si_la_eleccion_no_se_puede_guardar_vale_para_la_sesion(monkeypatch, auditoria):
    def fallar(*_):
        raise OSError("sin base")

    monkeypatch.setattr(modelos_db, "guardar_seleccion_modelo", fallar)

    pagina = _pulsar(_pagina(), "Usar este modelo")

    assert not pagina.exception
    assert pagina.session_state["modelo_elegido"]["modelo_recomendado"]["nombre"] == "Ridge"
    assert any("no se pudo guardar" in w.value for w in pagina.warning)
    assert _acciones(auditoria) == ["ERROR_GUARDAR_SELECCION", "SELECCION_MODELO"]
