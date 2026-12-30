"""
SHAP en clasificación (#18): todos los modelos se explican, y la pantalla y el reporte dicen qué.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import shap
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from streamlit.testing.v1 import AppTest

from src.modelos import entrenador, explicador
from src.ui import explicacion

PAGINA = str(Path(__file__).parent.parent / "pages" / "Machine Learning" / "09_Explicar_Modelo.py")


def _datos(n_clases, filas=90):
    """Solo 'temperatura' determina la clase; la clase 'c0' es la minoritaria."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(filas, 3)), columns=["presion", "temperatura", "humedad"])
    cortes = [0, 0.2, 1] if n_clases == 2 else [0, 0.2, 0.6, 1]
    y = pd.qcut(X["temperatura"], cortes, labels=[f"c{i}" for i in range(n_clases)]).astype(str)
    return X, y


def _entrenar(estimador, X, y):
    return make_pipeline(StandardScaler(), clone(estimador)).fit(X.to_numpy(), LabelEncoder().fit_transform(y))


@pytest.mark.parametrize("n_clases", [2, 3])
@pytest.mark.parametrize("nombre", list(entrenador.CLASSIFICATION_MODELS))
def test_todos_los_modelos_de_clasificacion_se_explican(ids, monkeypatch, nombre, n_clases):
    monkeypatch.setattr(explicador, "FILAS_CLASIFICACION", (30, 30))
    X, y = _datos(n_clases)
    modelo = _entrenar(entrenador.CLASSIFICATION_MODELS[nombre], X, y)

    tabla, valores = explicador.obtener_importancias_shap(modelo, X, **ids)

    assert tabla["feature"].iloc[0] == "temperatura"
    assert len(tabla) == 3
    # El gráfico recibe las mismas filas que se explicaron, sin escalar
    assert valores.values.shape == (30, 3, n_clases)
    assert valores.data.shape == (30, 3)
    assert set(valores.data[:, 0]) <= set(X["presion"])


def test_la_muestra_de_regresion_no_cambia():
    assert explicador.tamano_muestra(object(), 2000) is None
    assert explicador.tamano_muestra(object(), 2001) == 1000


@pytest.mark.parametrize(
    "n_clases, esperado",
    [
        (2, "Se explica la probabilidad de la clase «c0», la menos frecuente."),
        (3, "Las importancias promedian las 3 clases: c0, c1, c2."),
    ],
)
def test_la_pagina_explica_y_dice_que_explica(monkeypatch, n_clases, esperado):
    X, y = _datos(n_clases)
    modelo = _entrenar(LogisticRegression(), X, y)
    benchmarking = {
        "columnas_entrenamiento": list(X.columns), "clases": sorted(set(y)),
        "modelos_exitosos": [{"nombre": "m", "modelo_objeto": modelo}],
    }
    # El último de la base puede ser otro entrenamiento: se explica el de la sesión
    monkeypatch.setattr(entrenador, "obtener_ultimo_benchmarking", lambda **_: pytest.fail("no se lee la base"))
    pagina = AppTest.from_file(PAGINA, default_timeout=60)
    for clave, valor in {"df": X.assign(estado=y), "variable_objetivo": "estado",
                         "resultados_benchmarking": benchmarking,
                         "modelo_recomendado": {"modelo_recomendado": {"nombre": "m"}}}.items():
        pagina.session_state[clave] = valor

    next(b for b in pagina.run().button if b.label == "Explicar modelo").click().run()

    assert not pagina.error
    assert esperado in [mensaje.value for mensaje in pagina.info]
    assert [t.label for t in pagina.tabs] == (["c0", "c1", "c2"] if n_clases == 3 else [])
    assert pagina.session_state["interpretabilidad"]["alcance"] == esperado


def test_las_clases_numericas_se_toman_del_modelo():
    X, y = _datos(2)
    numeros = y.map({"c0": 7, "c1": 3})
    modelo = make_pipeline(StandardScaler(), LogisticRegression()).fit(X.to_numpy(), numeros)

    assert explicador.clases_explicadas(modelo, numeros) == (["3", "7"], 1)


def test_los_faltantes_se_explican_y_llegan_al_grafico_como_faltantes(ids):
    X, y = _datos(2)
    X.loc[::3, "presion"] = np.nan
    modelo = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression()).fit(X.to_numpy(), y)

    _, valores = explicador.obtener_importancias_shap(modelo, X, **ids)

    assert not np.isnan(valores.values).any()
    assert np.isnan(valores.data[:, 0]).sum() == 30


def test_un_modelo_sin_imputacion_solo_se_explica_si_no_hay_faltantes(ids):
    X, y = _datos(2)
    modelo = _entrenar(LogisticRegression(), X, y)

    explicador.obtener_importancias_shap(modelo, X, **ids)
    X.loc[0, "presion"] = np.nan
    with pytest.raises(ValueError, match="Volver a entrenar"):
        explicador.obtener_importancias_shap(modelo, X, **ids)


def test_los_puntos_grises_de_los_faltantes_quedan_a_la_vista(monkeypatch):
    dibujadas = []
    monkeypatch.setattr(explicacion, "mostrar_imagen", lambda figura, alt: dibujadas.append(figura))
    valores = np.random.default_rng(0).normal(size=(40, 1))
    datos = valores.copy()
    datos[:10] = np.nan

    explicacion._resumen(valores, shap.Explanation(valores, data=datos, feature_names=["presion"]))

    puntos = [c for c in dibujadas[0].axes[0].collections if len(c.get_offsets())]
    grises, de_color = sorted(puntos, key=lambda c: len(c.get_offsets()))
    assert (len(grises.get_offsets()), len(de_color.get_offsets())) == (10, 30)
    assert grises.get_zorder() > de_color.get_zorder()
