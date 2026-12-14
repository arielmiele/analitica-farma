"""
Caracterización de src/modelos/entrenador.py: preparación de datos y entrenamiento.

No se fijan valores exactos de métricas de modelos: pueden variar entre plataformas.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LinearRegression, LogisticRegression

from src.modelos import entrenador

METRICAS_CLASIFICACION = {"accuracy", "precision", "recall", "f1", "cv_score_media", "cv_score_std"}
METRICAS_REGRESION = {"r2", "mse", "rmse", "mae", "cv_score_media", "cv_score_std"}


@pytest.fixture
def datos():
    """60 filas, dos predictores numéricos y dos objetivos separables."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"temperatura": rng.normal(20, 3, 60), "presion": rng.normal(100, 10, 60)})
    y_reg = pd.Series(2 * X["temperatura"] + 0.5 * X["presion"], name="rendimiento")
    y_clf = pd.Series(np.where(y_reg > y_reg.median(), "alto", "bajo"), name="calidad")
    return X, y_reg, y_clf


@pytest.fixture
def persistencia(monkeypatch):
    """Intercepta el guardado del benchmarking y aísla los estimadores globales."""
    guardados = []
    monkeypatch.setattr(entrenador, "insertar_benchmarking_modelos", lambda resultados, *_: guardados.append(resultados) or 7)
    monkeypatch.setattr(entrenador, "insertar_historial_ejecucion", lambda **_: 1)
    for nombre_dict in ("CLASSIFICATION_MODELS", "REGRESSION_MODELS"):
        copias = {n: clone(m) for n, m in getattr(entrenador, nombre_dict).items()}
        monkeypatch.setattr(entrenador, nombre_dict, copias)
    return guardados


@pytest.mark.parametrize(
    "y, esperado",
    [
        (pd.Series(["a", "b"] * 10), "clasificacion"),
        (pd.Series([True, False] * 10), "clasificacion"),
        (pd.Series([0, 1] * 10), "clasificacion"),
        (pd.Series(np.arange(50) * 1.5), "regresion"),
        (pd.Series([1.1, 2.2, 3.3, 4.4]), "clasificacion"),  # continua, pero menos de 10 valores
    ],
)
def test_detectar_tipo_problema(y, esperado):
    assert entrenador.detectar_tipo_problema(y) == esperado


def test_preparar_datos_particiona_y_escala_con_train(datos):
    X, y_reg, _ = datos

    X_train, X_test, y_train, y_test, le = entrenador.preparar_datos(X, y_reg, "regresion")

    assert (len(X_train), len(X_test)) == (48, 12)
    assert X_train.mean(axis=0) == pytest.approx([0, 0], abs=1e-9)
    assert X_train.std(axis=0) == pytest.approx([1, 1])
    assert le is None
    assert isinstance(y_train, np.ndarray) and isinstance(y_test, np.ndarray)


def test_preparar_datos_es_reproducible(datos):
    X, y_reg, _ = datos

    primera = entrenador.preparar_datos(X, y_reg, "regresion")
    segunda = entrenador.preparar_datos(X, y_reg, "regresion")

    np.testing.assert_array_equal(primera[3], segunda[3])


def test_preparar_datos_codifica_etiquetas_de_texto(datos):
    X, _, y_clf = datos

    _, _, y_train, _, le = entrenador.preparar_datos(X, y_clf, "clasificacion")

    assert le.classes_.tolist() == ["alto", "bajo"]
    assert set(y_train) == {0, 1}


def test_preparar_datos_quita_columnas_vacias_o_infinitas(datos, auditoria):
    X, y_reg, _ = datos
    X = X.assign(vacia=np.nan, infinita=np.inf)

    X_train, *_ = entrenador.preparar_datos(X, y_reg, "regresion")

    assert X_train.shape[1] == 2
    assert [r["accion"] for r in auditoria] == ["COLUMNAS_ALL_NAN_ELIMINADAS"]


def test_preprocesar_descompone_fechas(ids):
    X = pd.DataFrame(
        {
            "alta": pd.to_datetime(["2024-01-02", "2025-03-04"]),
            "baja": ["2024-05-06", "2024-07-08"],
        }
    )

    resultado = entrenador.preparar_datos_para_ml(X, **ids)

    assert resultado.columns.tolist() == ["alta_año", "alta_mes", "alta_dia", "baja_año", "baja_mes", "baja_dia"]
    assert resultado["baja_mes"].tolist() == [5, 7]


def test_preprocesar_imputa_la_media(ids):
    X = pd.DataFrame({"peso": [1.0, np.nan, 3.0]})

    assert entrenador.preparar_datos_para_ml(X, **ids)["peso"].tolist() == [1.0, 2.0, 3.0]


@pytest.mark.parametrize("tipo", ["object", "category"])
def test_preprocesar_codifica_las_categoricas_como_numeros(ids, auditoria, tipo):
    X = pd.DataFrame({"peso": [1.0, 2.0, 3.0], "linea": pd.Series(["norte", "sur", None], dtype=tipo)})

    resultado = entrenador.preparar_datos_para_ml(X, **ids)

    # drop_first quita "norte"; linea_nan marca los valores faltantes
    assert resultado.columns.tolist() == ["peso", "linea_sur", "linea_nan"]
    assert resultado["linea_sur"].tolist() == [0, 1, 0]
    assert resultado["linea_nan"].tolist() == [0, 0, 1]
    assert "WARNING_COLUMNAS_NO_NUMERICAS" not in [r["accion"] for r in auditoria]


@pytest.mark.parametrize(
    "valores, tipo, esperado",
    [
        ([True, False, True], "bool", [1.0, 0.0, 1.0]),
        ([True, False, None], "boolean", [1.0, 0.0, 0.5]),  # el nulo se imputa con la media
    ],
)
def test_preprocesar_conserva_las_booleanas(ids, valores, tipo, esperado):
    X = pd.DataFrame({"piloto": pd.Series(valores, dtype=tipo)})

    assert entrenador.preparar_datos_para_ml(X, **ids)["piloto"].tolist() == esperado


def test_benchmarking_solo_con_categoricas_entrena(ids, persistencia):
    X = pd.DataFrame({"linea": ["norte", "sur", "este"] * 20, "piloto": [True, False] * 30})
    y = pd.Series(np.where(X["linea"] == "norte", "alto", "bajo"), name="calidad")

    resultados = entrenador.ejecutar_benchmarking(X, y, **ids)

    assert resultados["columnas_entrenamiento"] == ["piloto", "linea_norte", "linea_sur", "linea_nan"]
    assert len(resultados["modelos_exitosos"]) == resultados["total_modelos"]
    assert resultados["mejor_modelo"]["metricas"]["accuracy"] == 1.0


@pytest.mark.parametrize(
    "modelo, tipo_problema, metricas",
    [
        (LogisticRegression(), "clasificacion", METRICAS_CLASIFICACION),
        (LinearRegression(), "regresion", METRICAS_REGRESION),
    ],
)
def test_entrenar_modelo(datos, ids, modelo, tipo_problema, metricas):
    X, y_reg, y_clf = datos
    y = y_reg if tipo_problema == "regresion" else y_clf
    X_train, X_test, y_train, y_test, _ = entrenador.preparar_datos(X, y, tipo_problema)

    resultado = entrenador.entrenar_modelo(
        "modelo", modelo, X_train, y_train, X_test, y_test, tipo_problema, **ids
    )

    assert resultado["entrenado"] and resultado["error"] is None
    assert resultado["modelo_objeto"] is modelo  # entrena la instancia recibida, no una copia
    assert set(resultado["metricas"]) == metricas


def test_entrenar_modelo_que_falla_no_lanza(ids, auditoria):
    X = np.zeros((10, 1))
    y = np.zeros(10)  # una sola clase

    resultado = entrenador.entrenar_modelo(
        "modelo", LogisticRegression(), X, y, X, y, "clasificacion", **ids
    )

    assert not resultado["entrenado"]
    assert resultado["error"]
    assert [r["accion"] for r in auditoria] == ["ERROR_ENTRENAMIENTO"]


@pytest.mark.parametrize(
    "tipo_problema, total_modelos, metrica_orden",
    [("clasificacion", 8, "accuracy"), ("regresion", 10, "r2")],
)
def test_benchmarking_entrena_ordena_y_guarda(datos, ids, persistencia, tipo_problema, total_modelos, metrica_orden):
    X, y_reg, y_clf = datos
    y = y_reg if tipo_problema == "regresion" else y_clf

    resultados = entrenador.ejecutar_benchmarking(X, y, **ids)

    exitosos = resultados["modelos_exitosos"]
    puntajes = [m["metricas"][metrica_orden] for m in exitosos]
    assert resultados["tipo_problema"] == tipo_problema
    assert len(exitosos) == resultados["total_modelos"] == total_modelos
    assert puntajes == sorted(puntajes, reverse=True)
    assert resultados["mejor_modelo"] is exitosos[0]
    assert resultados["variable_objetivo"] == y.name
    assert resultados["columnas_entrenamiento"] == ["temperatura", "presion"]
    assert len(persistencia) == 1
    assert isinstance(persistencia[0]["X_test"], list)  # se guarda serializado
