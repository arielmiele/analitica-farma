"""
Cada gráfico de evaluación se dibuja. Ante un error devuelven una figura con el mensaje,
así que lo que se comprueba es que no quede ningún error auditado.
"""
import tomllib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex
from plotly.graph_objects import Figure
from sklearn.linear_model import LogisticRegression

from src.modelos import estilo_graficos, graficos_clasificacion, graficos_comparacion, graficos_regresion
from src.ui import calidad, graficos

TEMAS = tomllib.loads((Path(__file__).parents[1] / ".streamlit" / "config.toml").read_text(encoding="utf-8"))["theme"]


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
    leyenda = [curva.name for curva in figura.data]
    assert [t.split(" (")[0] for t in leyenda if not t.startswith("Aleatorio")] == esperadas


def test_la_comparacion_admite_en_el_test_una_clase_que_el_modelo_no_conoce(ids, auditoria):
    X = np.random.default_rng(0).normal(size=(30, 2))
    modelo = LogisticRegression().fit(X, np.arange(30) % 2)

    figura = graficos_clasificacion.comparar_modelos_roc({"m": {"modelo": modelo}}, X, np.arange(30) % 3, **ids)

    _sin_errores(figura, auditoria)
    assert not [r for r in auditoria if r["accion"].startswith("WARNING")]
    assert len(figura.data) == 2  # la del modelo y la de referencia


@pytest.mark.parametrize("normalizar", [None, "true"])
def test_la_matriz_de_confusion_dice_si_muestra_conteos_o_proporciones(normalizar, ids, auditoria):
    figura = graficos_clasificacion.generar_matriz_confusion(
        [0, 1, 0, 1], [0, 1, 1, 1], clases=["a", "b"], normalizar=normalizar, **ids
    )

    _sin_errores(figura, auditoria)
    assert figura.data[0].colorbar.title.text == ("Proporción" if normalizar else "Conteo")
    assert figura.data[0].z.tolist() == ([[0.5, 0.5], [0, 1]] if normalizar else [[1, 1], [0, 2]])


@pytest.mark.parametrize("ausente", [0, 1, 2])
def test_la_matriz_incluye_la_clase_que_se_predice_pero_no_esta_en_el_test(ausente, ids, auditoria):
    reales = [c for c in (0, 1, 2) if c != ausente] * 2
    predichas = [ausente, *reales[1:]]  # el modelo predice la clase que el test no tiene

    figura = graficos_clasificacion.generar_matriz_confusion(
        reales, predichas, clases=["a", "b", "c"], etiquetas=[0, 1, 2], **ids
    )

    _sin_errores(figura, auditoria)
    assert list(figura.data[0].x) == list(figura.data[0].y) == ["a", "b", "c"]


def test_graficos_de_regresion(ids, auditoria):
    reales = np.linspace(0, 10, 40)
    predichos = reales + np.random.default_rng(0).normal(size=40)

    _sin_errores(graficos_regresion.generar_grafico_residuos(reales, predichos, **ids), auditoria)
    _sin_errores(graficos_regresion.comparar_distribuciones(reales, predichos, **ids), auditoria)


def test_en_pantalla_la_imagen_toma_una_fraccion_del_ancho(monkeypatch):
    columnas, mostradas = [], []

    class Columna:
        def image(self, imagen, width, alt):
            mostradas.append(imagen[:4])

    monkeypatch.setattr(graficos.st, "columns", lambda partes: columnas.append(partes) or (Columna(), None))

    ancho = graficos.PULGADAS_DE_ANCHO_COMPLETO / 2

    graficos.mostrar_imagen(plt.figure(figsize=(ancho, 4)), alt="x")

    assert columnas == [[0.5, 0.5]]
    assert mostradas == [b"\x89PNG"]


def test_las_distribuciones_se_dibujan_aunque_el_modelo_prediga_siempre_lo_mismo(ids, auditoria):
    _sin_errores(graficos_regresion.comparar_distribuciones(np.arange(20.0), np.full(20, 9.5), **ids), auditoria)


def test_si_un_grafico_falla_se_ve_el_mensaje_y_queda_auditado(ids, auditoria):
    figura = graficos_regresion.generar_grafico_residuos(np.arange(3), np.arange(4), **ids)

    assert "Error al generar gráfico de residuos" in figura.layout.annotations[0].text
    assert [r["accion"] for r in auditoria] == ["ERROR_RESIDUOS"]


def test_el_histograma_cuenta_todos_los_valores_con_un_tope_de_intervalos():
    valores = np.append(np.random.default_rng(0).normal(size=500), 1e6)

    barras = graficos_comparacion.histograma(valores)

    assert sum(barras.y) == 501
    assert len(barras.x) <= 50


def test_el_ranking_muestra_primero_al_que_encabeza_el_orden():
    modelos = [{"nombre": n, "metricas": {"r2": v}} for n, v in (("a", 0.2), ("b", 0.9), ("c", None), ("d", -0.4))]

    figura = graficos_comparacion.grafico_ranking(modelos, "r2", "R²", True)

    assert list(figura.data[0].y) == ["b", "a", "d"]
    assert figura.layout.yaxis.autorange == "reversed"  # la primera barra queda arriba


def test_con_mas_curvas_que_colores_ninguna_se_repite():
    estilos = [tuple(estilo_graficos.estilo_de_serie(i).items()) for i in range(12)]

    assert len(set(estilos)) == 12


def test_los_dos_temas_usan_los_colores_de_los_graficos():
    for tema in ("light", "dark"):
        assert TEMAS[tema]["chartCategoricalColors"] == estilo_graficos.SERIES
        assert len(TEMAS[tema]["chartSequentialColors"]) == 10  # con otra cantidad Streamlit la ignora


@pytest.mark.parametrize("tema", ["light", "dark"])
def test_la_imagen_toma_el_fondo_y_el_texto_del_tema(tema, monkeypatch):
    class Contexto:
        class theme:
            type = tema

    monkeypatch.setattr(graficos.st, "context", Contexto)
    figura, ejes = plt.subplots()
    ejes.set_title("x")

    graficos._pintar(figura)

    assert to_hex(figura.get_facecolor()) == to_hex(ejes.get_facecolor()) == TEMAS[tema]["backgroundColor"]
    assert to_hex(ejes.title.get_color()) == TEMAS[tema]["textColor"]


def test_las_categorias_numericas_no_se_dibujan_como_una_escala():
    figura = calidad._frecuencias(pd.Series([10, 20, 10]).value_counts(), "turno")

    assert figura.layout.xaxis.type == "category"
    assert list(figura.data[0].x) == ["10", "20"]
