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
    multiclase = clases > 2

    for figura in (
        graficos_clasificacion.generar_matriz_confusion(y, modelo.predict(X), clases=nombres, **ids),
        graficos_clasificacion.generar_curva_roc(
            y, probabilidades, clases=nombres, multi_clase=multiclase, **ids),
        graficos_clasificacion.generar_curva_precision_recall(
            y, probabilidades, clases=nombres, multi_clase=multiclase, **ids),
    ):
        _sin_errores(figura, auditoria)

    if not multiclase:
        figura = graficos_clasificacion.comparar_modelos_roc({"m": {"modelo": modelo}}, X, y, **ids)
        _sin_errores(figura, auditoria)


def test_graficos_de_regresion(ids, auditoria):
    reales = np.linspace(0, 10, 40)
    predichos = reales + np.random.default_rng(0).normal(size=40)

    _sin_errores(graficos_regresion.generar_grafico_residuos(reales, predichos, **ids), auditoria)
    _sin_errores(graficos_regresion.comparar_distribuciones(reales, predichos, **ids), auditoria)


def test_en_pantalla_la_figura_toma_una_fraccion_del_ancho(monkeypatch):
    columnas, mostradas = [], []

    class Columna:
        def image(self, imagen, use_container_width):
            mostradas.append(imagen[:4])

    monkeypatch.setattr(graficos.st, "columns", lambda partes: columnas.append(partes) or (Columna(), None))

    ancho = graficos.PULGADAS_DE_ANCHO_COMPLETO / 2

    graficos.mostrar_figura(plt.figure(figsize=(ancho, 4)))

    assert columnas == [[0.5, 0.5]]
    assert mostradas == [b"\x89PNG"]
