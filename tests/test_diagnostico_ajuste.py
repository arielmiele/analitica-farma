"""Validación cruzada: un solo veredicto por modelo, consejos con los números del análisis y pestañas."""
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from streamlit.testing.v1 import AppTest

from src.modelos import diagnostico_ajuste, graficos_validacion, validacion_cruzada
from src.ui.validacion_cruzada import analisis as vista

PAGINA = str(Path(__file__).parent.parent / "pages" / "Machine Learning" / "07_Validacion_Cruzada.py")
PESTANAS = ["Diagnóstico", "Curvas de aprendizaje", "Puntaje por partición"]


def _cv(puntaje=0.8, desviacion=0.03):
    return {"mean_score": puntaje, "std_score": desviacion, "min_score": puntaje - 0.2, "max_score": puntaje + 0.1}


def _curvas(brecha=0.05, maxima=0.6, validacion=(0.5, 0.79, 0.8)):
    return {"final_gap": brecha, "max_gap": maxima, "train_sizes": [20, 100, 160],
            "validation_scores_mean": list(validacion)}


def _modelo(nombre, media, std=0.03):
    return {"nombre": nombre, "metricas": {}, "puntajes_cv": {"r2": {"media": media, "std": std}}}


def _consejos(cv=None, curvas=None, modelos=(), predictoras=("a", "b", "c")):
    cv, curvas = cv or _cv(), curvas or _curvas()
    modelo = _modelo("propio", 0.8)
    resultados = {"tipo_problema": "regresion", "modelos_exitosos": [modelo, *modelos],
                  "predictoras_seleccionadas": list(predictoras)}
    diagnostico = diagnostico_ajuste.diagnosticar(cv, curvas, "regresion")
    return diagnostico_ajuste.recomendar(diagnostico, cv, curvas, modelo, resultados)


@pytest.mark.parametrize("brecha, puntaje, esperado", [
    (0.10, 0.8, "equilibrado"),  # aunque la máxima de la curva sea 0,6
    (0.11, 0.8, "sobreajuste_moderado"),
    (0.15, 0.8, "sobreajuste_moderado"),
    (0.16, 0.8, "sobreajuste_alto"),
    (0.05, 0.4, "subajuste"),
    (0.16, 0.4, "sobreajuste_alto"),  # las dos cosas a la vez: manda la brecha
])
def test_un_solo_veredicto_segun_la_brecha_final_y_el_puntaje(brecha, puntaje, esperado):
    diagnostico = diagnostico_ajuste.diagnosticar(_cv(puntaje), _curvas(brecha), "regresion")

    assert diagnostico["veredicto"] == esperado
    assert diagnostico["puntaje_bajo"] is (puntaje < 0.5)


def test_el_puntaje_bajo_depende_del_tipo_de_problema():
    veredictos = [diagnostico_ajuste.diagnosticar(_cv(0.6), _curvas(), t)["veredicto"] for t in ("clasificacion", "regresion")]

    assert veredictos == ["subajuste", "equilibrado"]


def test_con_sobreajuste_propone_los_parecidos_y_quitar_predictoras():
    texto = " ".join(_consejos(curvas=_curvas(0.3), modelos=[_modelo("Ridge", 0.79), _modelo("Lasso", 0.5)]))

    assert "Ridge (0.79)" in texto and "Lasso" not in texto
    assert "3 predictoras" in texto
    assert "no mejora al sumar filas (0.79 con 100 filas, 0.80 con 160)" in texto


def test_con_una_sola_predictora_no_se_pide_quitarla():
    assert "predictoras" not in " ".join(_consejos(curvas=_curvas(0.3), predictoras=["a"]))


def test_con_subajuste_propone_solo_modelos_mejores_o_revisar_los_datos():
    sin_mejores = " ".join(_consejos(cv=_cv(0.4), modelos=[_modelo("Ridge", 0.79)]))
    con_mejores = " ".join(_consejos(cv=_cv(0.4), modelos=[_modelo("SVR", 0.9)]))

    assert "Ridge" not in sin_mejores and "Configurar datos" in sin_mejores
    assert "SVR (0.90)" in con_mejores


def test_sumar_filas_se_recomienda_solo_si_la_validacion_sube():
    assert any("cargar más datos" in c for c in _consejos(curvas=_curvas(validacion=(0.5, 0.7, 0.8))))
    assert not any("sumar filas" in c for c in _consejos())


def test_un_puntaje_que_cambia_mucho_entre_particiones_se_avisa():
    assert any("de 0.60 a 0.90" in c for c in _consejos(cv=_cv(desviacion=0.12)))
    assert len(_consejos()) == 1


@pytest.mark.parametrize("cv", [_cv(), _cv(0.4, 0.2)])
@pytest.mark.parametrize("brecha", [0.0, 0.12, 0.3])
@pytest.mark.parametrize("modelos", [[], [_modelo("a", 0.9), _modelo("b", 0.85), _modelo("c", 0.8)]])
def test_siempre_hay_entre_uno_y_cuatro_consejos(cv, brecha, modelos):
    assert 1 <= len(_consejos(cv, _curvas(brecha), modelos)) <= 4


def test_un_puntaje_que_no_se_pudo_calcular_no_pasa_por_bueno(monkeypatch, ids):
    monkeypatch.setattr(validacion_cruzada, "cross_val_score", lambda *_, **__: np.array([0.9, np.nan]))

    resultado = validacion_cruzada.ejecutar_validacion_cruzada_completa(None, None, None, "clasificacion", **ids)

    assert "alguna partición" in resultado["error"]


def _resultados(tipo):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(90, 2))
    if tipo == "clasificacion":
        y, estimador = np.arange(90) % 3, LogisticRegression()
        X[:, 0] += y * 3
        metrica = "f1_macro"
    else:
        y, estimador = X @ [2.0, 1.0] + rng.normal(size=90), LinearRegression()
        metrica = "r2"
    modelo = {"nombre": "m", "modelo_objeto": estimador.fit(X, y), "metricas": {},
              "puntajes_cv": {metrica: {"media": 0.8, "std": 0.05}}}
    datos = {"X_train": X.tolist(), "y_train": y.tolist(), "X_test": X.tolist(), "y_test": y.tolist()}
    return {"tipo_problema": tipo, "variable_objetivo": "y", "total_filas": 90, "metrica_cv": metrica,
            "predictoras_seleccionadas": ["a", "b"], "modelos_exitosos": [modelo], "modelos_fallidos": [], **datos}


@pytest.mark.parametrize("tipo, metrica", [("clasificacion", "F1 macro"), ("regresion", "R²")])
def test_cambiar_de_pestana_no_recalcula_ni_audita(monkeypatch, auditoria, tipo, metrica):
    calculos = []
    original = vista.generar_analisis_completo_validacion_cruzada
    monkeypatch.setattr(vista, "generar_analisis_completo_validacion_cruzada",
                        lambda *a, **k: calculos.append(1) or original(*a, **k))
    pagina = AppTest.from_file(PAGINA, default_timeout=60)
    for clave, valor in {"usuario_id": 7, "id_sesion": "s", "resultados_benchmarking": _resultados(tipo)}.items():
        pagina.session_state[clave] = valor
    pagina.run()
    next(b for b in pagina.button if "Ejecutar análisis" in b.label).click().run()
    assert not pagina.exception and not pagina.error
    assert [t.label for t in pagina.tabs] == PESTANAS
    acciones = [r["accion"] for r in auditoria]
    assert acciones.count("RECOMENDACIONES_AVANZADAS_OK") == acciones.count("DIAGNOSTICO_AVANZADO_OK") == 1

    auditoria.clear()
    graficos = []
    for pestana in PESTANAS:
        pagina.session_state["pestana_validacion"] = pestana
        pagina.run()
        assert not pagina.exception and not pagina.error
        graficos.append(len(pagina.get("plotly_chart")))
        if pestana == "Diagnóstico":
            assert any(metrica in m.label for m in pagina.metric)
            assert len(pagina.success) + len(pagina.warning) == 1  # un solo veredicto

    assert graficos == [0, 1, 1]
    assert len(calculos) == 1 and auditoria == []


def test_el_grafico_de_curvas_marca_el_mismo_limite_que_el_diagnostico():
    curvas = {"train_sizes": [10, 20], "train_scores_mean": [1, 0.9], "train_scores_std": [0, 0.1],
              "validation_scores_mean": [0.5, 0.8], "validation_scores_std": [0.1, 0.1], "overfitting_gap": [0.5, 0.1]}

    figura = graficos_validacion.grafico_curvas(curvas, "R²")

    limite = next(t for t in figura.data if "Límite" in (t.name or ""))
    assert set(limite.y) == {diagnostico_ajuste.BRECHA_MODERADA}
