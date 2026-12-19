"""
Lo que el usuario elige se respeta en los pasos siguientes: tipo de problema, predictoras,
modelo final y valores de los controles.
"""
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.modelos import entrenador, recomendador
from src.state.estado import estado

PAGINAS = Path(__file__).parent.parent / "pages"
CONFIGURAR = "Datos/04_Configurar_Datos.py"
ENTRENAR = "Machine Learning/05_Entrenar_Modelos.py"
RECOMENDAR = "Machine Learning/08_Recomendar_Modelo.py"

# Con pocos valores distintos, la detección automática propone clasificación
DF = pd.DataFrame({"nivel": [1, 2, 3] * 20, "peso": [float(i) for i in range(60)], "lote": ["a", "b"] * 30})


def _modelo(nombre, r2):
    return {"nombre": nombre, "tiempo_entrenamiento": 0.1,
            "metricas": {"r2": r2, "rmse": 1 - r2, "mae": 1 - r2, "mse": (1 - r2) ** 2}}


RESULTADOS = {
    "tipo_problema": "regresion", "variable_objetivo": "y",
    "modelos_exitosos": [_modelo("Ridge", 0.9), _modelo("SVR", 0.2)],
    "mejor_modelo": _modelo("Ridge", 0.9),
}


@pytest.fixture(autouse=True)
def sin_base(monkeypatch):
    monkeypatch.setattr(entrenador, "obtener_ultimo_benchmarking", MagicMock(return_value=None))
    monkeypatch.setattr(
        recomendador, "guardar_modelo_seleccionado", lambda **_: {"exito": True, "mensaje": "guardado"}
    )


def _pagina(ruta, **claves):
    pagina = AppTest.from_file(str(PAGINAS / ruta), default_timeout=60)
    for clave, valor in {"usuario_id": 7, "id_sesion": "s", **claves}.items():
        pagina.session_state[clave] = valor
    pagina.run()
    assert not pagina.exception
    return pagina


def _pulsar(pagina, texto):
    pagina = next(b for b in pagina.button if b.label == texto).click().run()
    assert not pagina.exception
    return pagina


def _selector(pagina, texto):
    return next(s for s in pagina.selectbox if texto in s.label)


def _tipo(pagina):
    return next(r for r in pagina.radio if r.label == "Tipo de problema:")


# ── Entrenar ─────────────────────────────────────────────────────────────────

def test_entrenar_respeta_el_tipo_configurado_y_deja_cambiarlo():
    pagina = _pagina(ENTRENAR, df=DF, variable_objetivo="nivel", tipo_problema="regresion")
    assert _tipo(pagina).value == "regresion"

    for elegido in ("clasificacion", "regresion"):
        _tipo(pagina).set_value(elegido).run()
        pagina.run()
        assert _tipo(pagina).value == elegido
        assert pagina.session_state["tipo_problema"] == elegido


def test_al_elegir_otra_objetivo_se_detecta_su_tipo():
    pagina = _pagina(ENTRENAR, df=DF, variable_objetivo="nivel", tipo_problema="regresion")

    _selector(pagina, "objetivo").select("lote").run()
    pagina.run()

    assert _tipo(pagina).value == "clasificacion"
    assert pagina.session_state["variable_objetivo"] == "lote"


def test_sin_objetivo_configurada_no_se_elige_la_primera_columna():
    pagina = _pagina(ENTRENAR, df=DF)

    assert _selector(pagina, "objetivo").value is None
    assert "variable_objetivo" not in pagina.session_state
    pagina = next(b for b in pagina.button if "Iniciar evaluación" in b.label).click().run()
    assert any("variable objetivo" in e.value for e in pagina.error)


# ── Configurar ───────────────────────────────────────────────────────────────

def test_modificar_la_configuracion_conserva_la_seleccion():
    pagina = _pagina(
        CONFIGURAR, df=DF, filename="x.csv", tipo_problema="regresion", paso_configuracion=2,
        variable_objetivo="peso", variables_predictoras=["nivel"],
    )

    pagina = _pulsar(pagina, "⬅️ Modificar configuración")

    assert _selector(pagina, "predecir").value == "peso"
    assert pagina.multiselect[0].value == ["nivel"]

    pagina.multiselect[0].set_value(["nivel", "lote"]).run()
    pagina.run()
    assert pagina.session_state["variables_predictoras"] == ["nivel", "lote"]


def test_al_elegir_la_objetivo_por_primera_vez_vienen_todas_las_predictoras():
    pagina = _pagina(CONFIGURAR, df=DF, filename="x.csv", tipo_problema="regresion", paso_configuracion=1)

    _selector(pagina, "predecir").select("peso").run()

    assert pagina.multiselect[0].value == ["nivel", "lote"]


# ── Modelo final y reporte ───────────────────────────────────────────────────

def _recomendar(**claves):
    pagina = _pagina(RECOMENDAR, resultados_benchmarking=RESULTADOS, **claves)
    return _pulsar(pagina, "🔍 Obtener recomendación")


def _nombre_final(pagina):
    eleccion = pagina.session_state["modelo_elegido"]
    return eleccion["modelo_recomendado"]["nombre"], eleccion["criterio_usado"]


def test_el_modelo_alternativo_queda_como_modelo_final_y_descarta_lo_anterior():
    pagina = _recomendar()
    pagina.session_state["interpretabilidad"] = {"modelo_id": "Ridge"}
    pagina.session_state["reporte_generado"] = True

    pagina.selectbox[0].set_value("SVR")
    pagina = _pulsar(pagina, "Seleccionar modelo alternativo")

    assert _nombre_final(pagina) == ("SVR", "elección del usuario")
    assert pagina.session_state["modelo_recomendado"]["modelo_recomendado"]["nombre"] == "Ridge"
    assert "interpretabilidad" not in pagina.session_state
    assert "reporte_generado" not in pagina.session_state


def test_seleccionar_el_mismo_recomendado_no_descarta_nada():
    pagina = _recomendar()
    pagina.session_state["interpretabilidad"] = {"modelo_id": "Ridge"}
    pagina.session_state["reporte_generado"] = True

    pagina = _pulsar(pagina, "✅ Seleccionar este modelo recomendado")

    assert _nombre_final(pagina) == ("Ridge", "r2")
    assert "interpretabilidad" in pagina.session_state
    assert "reporte_generado" in pagina.session_state


def test_una_recomendacion_con_otro_criterio_descarta_el_reporte_y_la_eleccion():
    pagina = _recomendar()
    pagina = _pulsar(pagina, "✅ Seleccionar este modelo recomendado")
    pagina.session_state["interpretabilidad"] = {"modelo_id": "Ridge"}
    pagina.session_state["reporte_generado"] = True

    pagina.radio[0].set_value("rmse")
    pagina = _pulsar(pagina, "🔍 Obtener recomendación")

    assert pagina.session_state["modelo_elegido"] is None
    assert "interpretabilidad" in pagina.session_state  # sigue siendo el mismo modelo
    assert "reporte_generado" not in pagina.session_state


def test_el_modelo_final_es_el_elegido_y_si_no_el_recomendado(monkeypatch):
    sesion = {"modelo_recomendado": "recomendado"}
    monkeypatch.setattr("streamlit.session_state", sesion)
    assert estado.modelo_final == "recomendado"

    sesion["modelo_elegido"] = "elegido"
    assert estado.modelo_final == "elegido"


# ── Controles ────────────────────────────────────────────────────────────────

def test_el_criterio_elegido_se_conserva_en_una_clave_por_tipo():
    pagina = _pagina(RECOMENDAR, resultados_benchmarking=RESULTADOS)

    pagina.radio[0].set_value("rmse").run()

    assert pagina.session_state["criterio_regresion"] == "rmse"
