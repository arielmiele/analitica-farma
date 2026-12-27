"""
Cada gráfico de evaluación se dibuja. Ante un error devuelven una figura con el mensaje,
así que lo que se comprueba es que no quede ningún error auditado.
"""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure
from sklearn.linear_model import LogisticRegression

from src.modelos import graficos_clasificacion, graficos_regresion
from src.ui import graficos


@pytest.fixture(autouse=True)
def cerrar_figuras():
    yield
    plt.close("all")


def _sin_errores(figura, auditoria):
    assert isinstance(figura, Figure)
    assert [r["detalles"] for r in auditoria if r["accion"].startswith("ERROR")] == []


@pytest.mark.parametrize("clases", [2, 3])
def test_graficos_de_clasificacion(clases, ids, auditoria):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 2))
    y = np.arange(60) % clases
    modelo = LogisticRegression().fit(X, y)
    probabilidades = modelo.predict_proba(X)
    nombres = [f"c{i}" for i in range(clases)]
    etiquetas = modelo.classes_

    for figura in (
        graficos_clasificacion.generar_matriz_confusion(y, modelo.predict(X), clases=nombres, **ids),
        graficos_clasificacion.generar_curva_roc(
            y, probabilidades, etiquetas=etiquetas, clases=nombres, **ids),
        graficos_clasificacion.generar_curva_precision_recall(
            y, probabilidades, etiquetas=etiquetas, clases=nombres, **ids),
    ):
        _sin_errores(figura, auditoria)

    if clases == 2:
        figura = graficos_clasificacion.comparar_modelos_roc({"m": {"modelo": modelo}}, X, y, **ids)
        _sin_errores(figura, auditoria)


@pytest.mark.parametrize("en_el_test, esperadas", [
    ([0, 1, 2], ["a", "b", "c"]),
    ([0, 2], ["a", "c"]),
    ([0, 1], ["a", "b"]),
])
@pytest.mark.parametrize("generar", [
    graficos_clasificacion.generar_curva_roc, graficos_clasificacion.generar_curva_precision_recall,
])
def test_hay_una_curva_por_clase_que_esta_en_el_test(generar, en_el_test, esperadas, ids, auditoria):
    reales = np.array(en_el_test * 4)

    figura = generar(reales, np.eye(3)[reales], etiquetas=[0, 1, 2], clases=["a", "b", "c"], **ids)

    _sin_errores(figura, auditoria)
    leyenda = [t.get_text() for t in figura.axes[0].get_legend().get_texts()]
    assert [t.split(" (")[0] for t in leyenda if not t.startswith("Aleatorio")] == esperadas


def test_la_comparacion_admite_en_el_test_una_clase_que_el_modelo_no_conoce(ids, auditoria):
    X = np.random.default_rng(0).normal(size=(30, 2))
    modelo = LogisticRegression().fit(X, np.arange(30) % 2)

    figura = graficos_clasificacion.comparar_modelos_roc({"m": {"modelo": modelo}}, X, np.arange(30) % 3, **ids)

    _sin_errores(figura, auditoria)
    assert not [r for r in auditoria if r["accion"].startswith("WARNING")]
    assert len(figura.axes[0].lines) == 2  # la del modelo y la de referencia


@pytest.mark.parametrize("normalizar", [None, "true"])
def test_la_matriz_de_confusion_tiene_una_sola_barra_de_color(normalizar, ids, auditoria):
    figura = graficos_clasificacion.generar_matriz_confusion(
        [0, 1, 0, 1], [0, 1, 1, 1], clases=["a", "b"], normalizar=normalizar, **ids
    )

    _sin_errores(figura, auditoria)
    assert len(figura.axes) == 2  # la matriz y su barra
    assert figura.axes[1].get_ylabel() == ("Proporción" if normalizar else "Conteo")


@pytest.mark.parametrize("ausente", [0, 1, 2])
def test_la_matriz_incluye_la_clase_que_se_predice_pero_no_esta_en_el_test(ausente, ids, auditoria):
    reales = [c for c in (0, 1, 2) if c != ausente] * 2
    predichas = [ausente, *reales[1:]]  # el modelo predice la clase que el test no tiene

    figura = graficos_clasificacion.generar_matriz_confusion(
        reales, predichas, clases=["a", "b", "c"], etiquetas=[0, 1, 2], **ids
    )

    _sin_errores(figura, auditoria)
    assert [t.get_text() for t in figura.axes[0].get_xticklabels()] == ["a", "b", "c"]
    assert [t.get_text() for t in figura.axes[0].get_yticklabels()] == ["a", "b", "c"]


def test_graficos_de_regresion(ids, auditoria):
    reales = np.linspace(0, 10, 40)
    predichos = reales + np.random.default_rng(0).normal(size=40)

    _sin_errores(graficos_regresion.generar_grafico_residuos(reales, predichos, **ids), auditoria)
    _sin_errores(graficos_regresion.comparar_distribuciones(reales, predichos, **ids), auditoria)


def test_en_pantalla_la_figura_toma_una_fraccion_del_ancho(monkeypatch):
    columnas, mostradas = [], []

    class Columna:
        def image(self, imagen, width, alt):
            mostradas.append(imagen[:4])

    monkeypatch.setattr(graficos.st, "columns", lambda partes: columnas.append(partes) or (Columna(), None))

    ancho = graficos.PULGADAS_DE_ANCHO_COMPLETO / 2

    graficos.mostrar_figura(plt.figure(figsize=(ancho, 4)), alt="x")

    assert columnas == [[0.5, 0.5]]
    assert mostradas == [b"\x89PNG"]
