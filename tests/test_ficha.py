"""
Ficha de reproducibilidad (PEN-25): se toma al entrenar, se guarda con el entrenamiento y el PDF
la muestra sin completar con valores actuales lo que no quedó registrado.
"""
import json

import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.linear_model import LinearRegression, Ridge
from test_reporte import _texto

from src.config.ajustes import SEMILLA
from src.database.formatos import a_json
from src.modelos import entrenador, preprocesamiento
from src.reportes import generador
from src.services import entrenamiento


@pytest.fixture
def guardados(monkeypatch):
    """Lo que iría a la base, pasado por JSON como al guardarlo. Catálogo corto: acá no importa cuál gana."""
    filas = []
    monkeypatch.setattr(entrenador, "REGRESSION_MODELS", {"LinearRegression": LinearRegression(), "Ridge": Ridge()})
    monkeypatch.setattr(entrenador, "insertar_benchmarking_modelos",
                        lambda resultados, *_: filas.append(json.loads(json.dumps(a_json(resultados)))) or 7)
    monkeypatch.setattr(entrenador, "insertar_historial_ejecucion", lambda **_: 1)
    monkeypatch.setattr(entrenamiento.configurador, "guardar_configuracion_modelo", lambda *_, **__: 1)
    return filas


def _entrenar(ids, opcion_fecha=None, con_fecha=True):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"temperatura": rng.normal(20, 3, 60), "presion": rng.normal(100, 10, 60)})
    df["rendimiento"] = 2 * df["temperatura"] + rng.normal(0, 1, 60)
    predictoras = ["temperatura", "presion"]
    if con_fecha:
        df["alta"] = pd.date_range("2024-01-01", periods=60).strftime("%d/%m/%Y")
        predictoras.append("alta")
    plan = entrenamiento.plan_de_entrenamiento(df, predictoras, "rendimiento", "regresion", 0.2, "r2")
    if opcion_fecha:
        plan["opcion_fecha"] = opcion_fecha
    resultados, _ = entrenamiento.entrenar(df, plan, 1, **ids)
    return resultados


def _pdf(benchmarking, seleccion):
    return _texto(generador.generar_reporte_completo(
        calidad_datos={"mensaje": "-"},
        benchmarking=benchmarking,
        modelo_seleccionado=seleccion,
        interpretabilidad={"mensaje": "-"},
        nombre_dataset="lotes.csv",
        usuario="usuario-test",
        id_sesion="s",
    )["pdf_bytes"])


@pytest.mark.parametrize("opcion", [
    preprocesamiento.FECHAS_CONVERTIR, preprocesamiento.FECHAS_ELIMINAR, preprocesamiento.FECHAS_MANTENER,
])
def test_la_ficha_se_guarda_con_el_entrenamiento(ids, guardados, opcion):
    resultados = _entrenar(ids, opcion)

    ficha = guardados[0]["ficha"]
    assert ficha == resultados["ficha"]
    assert ficha["semilla"] == SEMILLA
    assert ficha["pliegues"] == 5
    assert ficha["versiones"]["scikit-learn"] == sklearn.__version__
    assert set(ficha["versiones"]) == {"Python", "scikit-learn", "numpy", "pandas", "scipy", "joblib"}
    assert ficha["fecha"].endswith("+00:00")
    assert ficha["fechas"] == {"opcion": opcion, "columnas": ["alta"]}


def test_sin_columnas_de_fecha_la_ficha_lo_dice(ids, guardados):
    resultados = _entrenar(ids, con_fecha=False)

    assert resultados["ficha"]["fechas"] is None
    assert "Sin columnas de fecha" in _pdf(resultados, {"mensaje": "-"})


def test_el_pdf_muestra_la_ficha_y_los_parametros_del_modelo_elegido(ids, guardados):
    resultados = _entrenar(ids, preprocesamiento.FECHAS_CONVERTIR)
    elegido = resultados["modelos_exitosos"][-1]  # no el mejor
    elegido["metadatos"]["parametros"]["marca"] = "solo-del-elegido"

    texto = _pdf(resultados, {"modelo_recomendado": elegido, "criterio_usado": "r2"})

    assert "6. Ficha de reproducibilidad" in texto
    assert resultados["huella_origen"] in texto
    assert resultados["ficha"]["fecha"] in texto
    assert resultados["ficha"]["versiones"]["numpy"] in texto
    assert f"modelo elegido \\({elegido['nombre']}\\)" in texto
    assert "solo-del-elegido" in texto
    assert "fit_intercept" in texto
    assert "No registrado" not in texto


def test_un_entrenamiento_anterior_no_se_completa_con_los_valores_actuales():
    modelo = {"nombre": "Ridge", "metricas": {"r2": 0.9},
              "metadatos": {"version_sklearn": "1.0.0-vieja", "parametros": {"alpha": 1.0}}}
    anterior = {"tipo_problema": "regresion", "modelos_exitosos": [modelo], "variable_objetivo": "rendimiento"}

    texto = _pdf(anterior, {"modelo_recomendado": modelo})

    assert "anterior a la ficha" in texto
    assert "1.0.0-vieja" in texto
    assert "alpha" in texto
    assert "No registrado" in texto
    assert sklearn.__version__ not in texto
    assert np.__version__ not in texto


def test_sin_modelo_elegido_no_se_informan_parametros(ids, guardados):
    texto = _pdf(_entrenar(ids, con_fecha=False), {"mensaje": "-"})

    assert "No hay un modelo elegido" in texto
    assert "fit_intercept" not in texto
