"""
Recomendar (página 08): cada criterio ordena por validación cruzada, y qué se ofrece cuando
el entrenamiento es de una versión anterior o ningún modelo tiene puntaje.
"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.database import modelos_db
from src.modelos import criterios

PAGINA = str(Path(__file__).parent.parent / "pages" / "Machine Learning" / "08_Recomendar_Modelo.py")
DE_PRUEBA = {
    "clasificacion": ["accuracy", "precision_macro", "recall_macro", "f1_macro"],
    "regresion": ["r2", "mse", "rmse", "mae"],
}


def _resultados(tipo, puntajes, metrica):
    """`puntajes`: por modelo, un número entre 0 y 1 que es mejor cuanto más alto. En la prueba es al revés."""
    modelos = [
        {"nombre": nombre, "tiempo_entrenamiento": 0.1, "posicion_catalogo": i,
         "metricas": dict.fromkeys(DE_PRUEBA[tipo], 0.5 if valor is None else 1 - valor),
         "puntajes_cv": {
             c: {"media": 1 - valor if valor is not None and c in criterios.MENOR_ES_MEJOR else valor, "std": 0.1}
             for c in criterios.CRITERIOS[tipo]
         }}
        for i, (nombre, valor) in enumerate(puntajes.items())
    ]
    resultados = {"tipo_problema": tipo, "variable_objetivo": "y", "metrica_cv": metrica, "modelos_exitosos": modelos}
    mejor = criterios.ordenar(modelos, metrica, resultados)[0]
    if criterios.puntaje(mejor, metrica, resultados) is None:
        mejor = None
    return {**resultados, "mejor_modelo": mejor, "regla_orden": criterios.regla_de_orden(metrica, mejor, resultados)}


def _pagina(resultados):
    pagina = AppTest.from_file(PAGINA, default_timeout=60)
    pagina.session_state["resultados_benchmarking"] = resultados
    return pagina.run()


def _pulsar(pagina, texto):
    return next(b for b in pagina.button if b.label == texto).click().run()


@pytest.mark.parametrize("tipo, criterio", [(t, c) for t, nombres in criterios.CRITERIOS.items() for c in nombres])
def test_recomienda_con_cada_criterio_sin_mirar_la_prueba(tipo, criterio):
    pagina = _pagina(_resultados(tipo, {"A": 0.6, "B": 0.9}, "f1_macro" if tipo == "clasificacion" else "r2"))

    pagina.radio[0].set_value(criterio).run()
    _pulsar(pagina, "Obtener recomendación")

    assert not pagina.exception and not pagina.error
    assert pagina.dataframe[0].value["Modelo"].tolist() == ["B", "A"]


@pytest.mark.parametrize("metrica", ["f1_macro", "balanced_accuracy", "accuracy"])
def test_el_criterio_inicial_es_la_metrica_del_entrenamiento(metrica):
    assert _pagina(_resultados("clasificacion", {"A": 0.6, "B": 0.9}, metrica)).radio[0].value == metrica


def test_un_entrenamiento_anterior_conserva_su_ganador_y_ofrece_solo_su_metrica():
    def modelo(nombre, accuracy, f1_macro_cv):
        return {"nombre": nombre, "tiempo_entrenamiento": 0.1, "metricas": {
            "accuracy": accuracy, "precision": 0.8, "recall": accuracy, "f1": 0.8,
            "cv_score_media": f1_macro_cv, "cv_score_std": 0.1}}
    modelos = [modelo("Ganaba", 0.95, 0.5), modelo("Otro", 0.9, 0.7)]
    pagina = _pagina({
        "tipo_problema": "clasificacion", "variable_objetivo": "y", "metrica_cv": "f1_macro",
        "modelos_exitosos": modelos, "mejor_modelo": modelos[0],
    })

    assert any("**Modelo:** Ganaba" in m.value for m in pagina.markdown)
    assert any("se eligió por Accuracy (prueba)" in i.value for i in pagina.info)
    assert [o.split(" (")[0] for o in pagina.radio[0].options] == ["F1 macro"]

    _pulsar(pagina, "Obtener recomendación")
    assert not pagina.exception
    assert pagina.dataframe[0].value["Modelo"].tolist() == ["Otro", "Ganaba"]


def test_sin_ningun_puntaje_se_elige_a_mano(monkeypatch):
    guardados = []
    monkeypatch.setattr(modelos_db, "guardar_seleccion_modelo", lambda *datos: guardados.append(datos[1:3]))
    pagina = _pagina(_resultados("clasificacion", {"A": None, "B": None}, "f1_macro"))

    assert not pagina.exception and not pagina.radio
    assert not any(b.label == "Obtener recomendación" for b in pagina.button)
    pagina.selectbox[0].set_value("B")
    _pulsar(pagina, "Usar este modelo")

    assert not pagina.exception
    assert guardados == [("B", "elección del usuario")]
