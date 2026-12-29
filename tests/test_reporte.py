"""
El reporte PDF muestra lo que las páginas guardan en la sesión.

Los tres fallos que cubren estos tests eran desajustes entre quien escribe un dato y quien lo lee.
"""
import re
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from streamlit.testing.v1 import AppTest

from src.modelos.explicador import importancias_por_variable, obtener_importancias_shap
from src.reportes import generador, pdf

PAGINA = str(Path(__file__).parent.parent / "pages" / "Reportes" / "10_Reporte.py")


def _texto(pdf_bytes):
    """Texto de un PDF de fpdf2, sin sumar una dependencia solo para leerlo."""
    partes = []
    for flujo in re.findall(rb"stream\n(.*?)\nendstream", pdf_bytes, re.DOTALL):
        try:
            contenido = zlib.decompress(flujo)
        except zlib.error:
            continue  # las imágenes no son texto
        partes += re.findall(rb"\((.*?)\) Tj", contenido)
    return b"\n".join(partes).decode("latin-1")


def _importancias(ids):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(30, 2)), columns=["presion", "temperatura"])
    modelo = make_pipeline(StandardScaler(), LinearRegression()).fit(X.to_numpy(), 3 * X["presion"] + X["temperatura"])
    tabla, _ = obtener_importancias_shap(modelo, X, **ids)
    return importancias_por_variable(tabla)


def test_la_interpretabilidad_muestra_cada_variable_con_su_importancia(ids):
    importancias = _importancias(ids)

    resultado = generador.generar_reporte_completo(
        calidad_datos={"mensaje": "-"},
        benchmarking={"mensaje": "-"},
        modelo_seleccionado={"mensaje": "-"},
        interpretabilidad={"modelo_id": "Regresion Lineal", "importancias": importancias,
                           "alcance": "Se explica la clase falla."},
        nombre_dataset="lotes.csv",
        usuario="usuario-test",
        id_sesion="s",
    )

    texto = _texto(resultado["pdf_bytes"])
    assert "Se explica la clase falla." in texto
    assert set(importancias) == {"presion", "temperatura"}
    for variable, valor in importancias.items():
        assert valor > 0
        assert f"{variable}  [{valor:.6f}]" in texto


@pytest.fixture
def ejes(monkeypatch):
    """Guarda los ejes de cada gráfico al exportarlo, para revisarlos sin mirar la imagen."""
    dibujados = []
    original = Figure.savefig

    def espiar(figura, *args, **kwargs):
        dibujados.append(figura.axes[0])
        return original(figura, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", espiar)
    return dibujados


def test_la_comparacion_de_modelos_muestra_los_r2_negativos(ejes):
    modelos = [{"nombre": "Lasso", "metricas": {"r2": -0.05}},
               {"nombre": "DecisionTree", "metricas": {"r2": -3.3}}]

    pdf._grafico_barras_modelos({"tipo_problema": "regresion", "modelos_exitosos": modelos})

    izquierda, derecha = ejes[0].get_xlim()
    assert izquierda < -3.3
    assert derecha > 1
    assert all(izquierda < texto.get_position()[0] < derecha for texto in ejes[0].texts)


def test_el_ruido_de_redondeo_no_se_dibuja_como_importancia(ejes):
    pdf._grafico_shap({"peso": 1e-14, "codigo": 3e-15})

    assert [barra.get_width() for barra in ejes[0].patches] == [0, 0]
    assert ejes[0].get_xlim() == (0, 1)


def test_una_fila_al_final_de_la_pagina_pasa_entera_a_la_siguiente():
    documento = pdf._PDF()
    documento.set_meta(usuario="u", fecha="f", id_sesion="s")
    documento.set_auto_page_break(auto=True, margin=18)
    documento.add_page()
    documento.set_y(documento.h - 18 - 3)  # queda la mitad de una fila

    pdf._fila(documento, "Criterio", "F1 macro")

    assert documento.page == 2
    assert documento.get_y() == pytest.approx(documento.t_margin + 6)


def test_sin_archivo_cargado_el_pdf_conserva_un_nombre_corto(monkeypatch):
    monkeypatch.setattr(generador, "guardar_reporte", lambda **campos: "reporte-test")
    pagina = AppTest.from_file(PAGINA, default_timeout=60)
    pagina.session_state["modelo_recomendado"] = {"modelo_recomendado": {"nombre": "m"}}
    pagina.run()

    next(b for b in pagina.button if "Generar" in b.label).click()
    pagina.run()

    assert pagina.session_state["resultado_reporte"]["nombre_archivo"].startswith("Reporte_sin nombre_")


def test_la_pagina_de_reporte_usa_el_archivo_cargado_y_el_criterio_elegido(monkeypatch):
    # Sin esto, un secrets.toml local podría mandar el reporte a Supabase
    guardado = {}
    monkeypatch.setattr(generador, "guardar_reporte", lambda **campos: guardado.update(campos) or "reporte-test")
    pagina = AppTest.from_file(PAGINA, default_timeout=60)
    pagina.session_state["filename"] = "lotes.csv"
    pagina.session_state["resultados_benchmarking"] = {"id": 4, "tipo_problema": "regresion", "modelos_exitosos": []}
    pagina.session_state["modelo_recomendado"] = {
        "modelo_recomendado": {"nombre": "Regresion Lineal", "metricas": {"r2": 0.9}},
        "criterio_usado": "rmse",
    }
    pagina.run()

    next(b for b in pagina.button if "Generar" in b.label).click()
    pagina.run()

    assert not pagina.exception
    resultado = pagina.session_state["resultado_reporte"]
    texto = _texto(resultado["pdf_bytes"])
    assert "Dataset: lotes.csv" in texto
    assert "rmse" in texto
    assert guardado["id_benchmarking"] == 4
    assert re.fullmatch(r"Reporte_lotes_\d{8}_\d{6}\.pdf", resultado["nombre_archivo"])


def test_el_reporte_se_puede_volver_a_generar_a_pedido(monkeypatch, auditoria):
    monkeypatch.setattr(generador, "guardar_reporte", lambda **campos: "reporte-test")
    pagina = AppTest.from_file(PAGINA, default_timeout=60)
    pagina.session_state["filename"] = "lotes.csv"
    pagina.session_state["modelo_recomendado"] = {"modelo_recomendado": {"nombre": "m"}}
    pagina.run()
    next(b for b in pagina.button if "Generar" in b.label).click()
    pagina.run()
    assert "No existen datos de calidad" in _texto(pagina.session_state["resultado_reporte"]["pdf_bytes"])

    pagina.session_state["calidad_datos"] = {"global": {"filas": 123}}
    pagina.run()
    next(b for b in pagina.button if b.label == "Volver a generar el reporte").click()
    pagina.run()

    assert not pagina.exception and not pagina.error
    texto = _texto(pagina.session_state["resultado_reporte"]["pdf_bytes"])
    assert "No existen datos de calidad" not in texto
    assert "123" in texto
    assert [r["accion"] for r in auditoria] == ["GENERAR_REPORTE", "GENERAR_REPORTE"]


def test_la_pagina_no_anuncia_secciones_que_el_pdf_no_tiene():
    pagina = AppTest.from_file(PAGINA, default_timeout=60).run()

    assert not any("transformaciones" in m.value for m in pagina.markdown)
