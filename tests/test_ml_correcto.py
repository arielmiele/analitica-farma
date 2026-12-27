"""
Rigor de ML (#14): sin fuga en la validación cruzada, partición estratificada, métrica elegible,
semilla única y estimadores propios. También lo que las páginas 05 y 09 le pasan al modelo.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import shap
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted
from streamlit.testing.v1 import AppTest

from src.modelos import configurador, entrenador, preprocesamiento, validacion_cruzada
from src.modelos.explicador import obtener_importancias_shap

RAIZ = Path(__file__).parent.parent
PAGINAS = RAIZ / "pages" / "Machine Learning"


@pytest.fixture
def datos():
    """100 filas y dos clases desbalanceadas (80/20)."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"temperatura": rng.normal(20, 3, 100), "presion": rng.normal(100, 10, 100)})
    y = pd.Series(np.where(X["temperatura"] > X["temperatura"].quantile(0.8), "falla", "ok"), name="estado")
    return X, y


@pytest.fixture
def guardado(monkeypatch):
    """Benchmarking sin base de datos y sin serializar, para poder mirar los modelos entrenados."""
    monkeypatch.setattr(entrenador, "insertar_benchmarking_modelos", lambda *_: 7)
    monkeypatch.setattr(entrenador, "insertar_historial_ejecucion", lambda **_: 1)
    monkeypatch.setattr(entrenador, "serializar_modelos_benchmarking", lambda resultados, *_: resultados)


def _solo_logistica(monkeypatch):
    monkeypatch.setattr(entrenador, "CLASSIFICATION_MODELS", {"LogisticRegression": LogisticRegression()})


def test_el_escalado_se_ajusta_en_cada_pliegue_solo_con_su_entrenamiento(datos, ids, guardado, monkeypatch):
    X, y = datos
    _solo_logistica(monkeypatch)
    ajustes = []
    original = StandardScaler.fit

    def espiar(self, datos_ajuste, *args, **kwargs):
        ajustes.append(np.array(datos_ajuste))
        return original(self, datos_ajuste, *args, **kwargs)

    monkeypatch.setattr(StandardScaler, "fit", espiar)

    entrenador.ejecutar_benchmarking(X, y, **ids)

    # Un ajuste con todo el train (80 filas) y uno por pliegue, con las 64 de su entrenamiento
    assert [len(a) for a in ajustes] == [80, 64, 64, 64, 64, 64]
    assert all(not np.allclose(a.mean(axis=0), 0) for a in ajustes)  # reciben datos sin escalar


def test_los_faltantes_se_completan_con_la_media_del_entrenamiento_de_cada_pliegue(datos, ids, guardado, monkeypatch):
    X, y = datos
    X = X.copy()
    X.loc[::4, "presion"] = np.nan
    _solo_logistica(monkeypatch)
    ajustes = []
    original = SimpleImputer.fit

    def espiar(self, datos_ajuste, *args, **kwargs):
        ajustes.append(np.array(datos_ajuste))
        return original(self, datos_ajuste, *args, **kwargs)

    monkeypatch.setattr(SimpleImputer, "fit", espiar)

    resultados = entrenador.ejecutar_benchmarking(X, y, **ids)

    assert [len(a) for a in ajustes] == [80, 64, 64, 64, 64, 64]
    assert all(np.isnan(a).any() for a in ajustes)  # nadie los completó antes
    assert np.isnan(resultados["X_test"]).any()
    medias = resultados["mejor_modelo"]["modelo_objeto"]["imputacion"].statistics_
    np.testing.assert_allclose(medias, np.nanmean(resultados["X_train"], axis=0))
    assert medias[1] != pytest.approx(X["presion"].mean())  # la de todo el dataset sería una fuga


def test_la_particion_respeta_la_proporcion_de_clases(datos, ids):
    X, y = datos

    _, _, y_train, y_test, le, avisos = preprocesamiento.preparar_datos(X, y, "clasificacion", **ids)

    falla = le.transform(["falla"])[0]
    assert (y_train == falla).sum() == 16 and (y_test == falla).sum() == 4
    assert avisos == []


def test_una_clase_con_una_sola_fila_avisa_y_entrena(datos, ids, guardado, auditoria):
    X, y = datos
    y = y.copy()
    y.iloc[0] = "rara"

    resultados = entrenador.ejecutar_benchmarking(X, y, **ids)

    assert "'rara' (1 fila)" in resultados["avisos"][0]
    assert "menos de 5" in resultados["avisos"][1]
    assert resultados["modelos_exitosos"]
    assert "WARNING_CLASES_POCAS_MUESTRAS" in [r["accion"] for r in auditoria]


def test_no_estratifica_si_las_clases_no_entran_en_la_prueba(ids):
    X = pd.DataFrame({"x": np.arange(20.0)})
    y = pd.Series(list("abcdefghij") * 2)

    *_, avisos = preprocesamiento.preparar_datos(X, y, "clasificacion", test_size=0.2, **ids)

    assert "no entran en las 4 filas" in avisos[0]


def test_cada_benchmarking_entrena_copias_nuevas(datos, ids, guardado):
    X, y = datos

    primero = entrenador.ejecutar_benchmarking(X, y, **ids)
    segundo = entrenador.ejecutar_benchmarking(X, y, **ids)

    def objetos(resultados):
        return [o for m in resultados["modelos_exitosos"] for o in (m["modelo_objeto"], m["modelo_objeto"][-1])]

    assert not {id(o) for o in objetos(primero)} & {id(o) for o in objetos(segundo)}
    for estimador in entrenador.CLASSIFICATION_MODELS.values():
        with pytest.raises(Exception, match="not fitted"):
            check_is_fitted(estimador)


@pytest.mark.parametrize("elegida, guardada", [(None, "f1_macro"), ("balanced_accuracy", "balanced_accuracy")])
def test_metrica_de_validacion_cruzada(datos, ids, guardado, monkeypatch, elegida, guardada):
    X, y = datos
    _solo_logistica(monkeypatch)
    opciones = {"metrica_cv": elegida} if elegida else {}

    resultados = entrenador.ejecutar_benchmarking(X, y, **opciones, **ids)

    assert resultados["metrica_cv"] == guardada
    assert resultados["mejor_modelo"]["metricas"]["cv_score_media"] > 0.5


@pytest.mark.parametrize("extra, esperada", [({"metrica_cv": "f1_macro"}, "f1_macro"), ({}, "accuracy")])
def test_la_validacion_cruzada_usa_la_metrica_del_benchmarking(datos, ids, extra, esperada):
    X, y = datos
    modelo = make_pipeline(StandardScaler(), LogisticRegression()).fit(X.to_numpy(), y)
    benchmarking = {"X_test": X.to_numpy().tolist(), "y_test": y.tolist(), "tipo_problema": "clasificacion", **extra}

    analisis = validacion_cruzada.generar_analisis_completo_validacion_cruzada(
        {"nombre": "m", "modelo_objeto": modelo, "metricas": {}}, benchmarking, **ids
    )

    assert analisis["cv_results_completos"]["scoring_metric"] == esperada
    assert analisis["learning_curves"]["scoring_metric"] == esperada


def _validar(datos, ids, benchmarking=None, **opciones):
    X, y = datos
    modelo = make_pipeline(StandardScaler(), LogisticRegression()).fit(X.to_numpy(), y)
    base = {"X_test": X.to_numpy()[:20].tolist(), "y_test": y.iloc[:20].tolist(), "tipo_problema": "clasificacion"}
    return validacion_cruzada.generar_analisis_completo_validacion_cruzada(
        {"nombre": "m", "modelo_objeto": modelo, "metricas": {}}, {**base, **(benchmarking or {})}, **opciones, **ids
    )


def test_el_benchmarking_guarda_el_entrenamiento_y_la_validacion_lo_usa(datos, ids, guardado, monkeypatch):
    X, y = datos
    _solo_logistica(monkeypatch)
    persistido = []
    monkeypatch.setattr(entrenador, "insertar_benchmarking_modelos", lambda r, *_: persistido.append(r) or 7)

    resultados = entrenador.ejecutar_benchmarking(X, y, **ids)

    assert len(persistido[0]["X_train"]) == len(persistido[0]["y_train"]) == 80
    assert isinstance(persistido[0]["X_train"], list)  # se guarda serializado
    analisis = _validar(datos, ids, {"X_train": resultados["X_train"], "y_train": resultados["y_train"]})
    assert analisis["datos_disponibles"]["origen"] == "entrenamiento"
    assert analisis["datos_disponibles"]["filas"] == 80


def test_un_benchmarking_anterior_se_valida_con_la_prueba(datos, ids):
    X, y = datos
    analisis = _validar((X, y), ids, {"X_test": X.to_numpy().tolist(), "y_test": y.tolist()})

    assert analisis["datos_disponibles"]["origen"] == "prueba"
    assert analisis["datos_disponibles"]["filas"] == 100


def test_se_usan_los_folds_y_los_puntos_elegidos(datos, ids):
    X, y = datos
    analisis = _validar(datos, ids, {"X_train": X.to_numpy().tolist(), "y_train": y.tolist()}, cv_folds=4, n_puntos=6)

    assert len(analisis["cv_scores"]) == 4
    assert len(analisis["learning_curves"]["train_sizes"]) == 6


def test_las_curvas_mezclan_las_filas_antes_de_recortar(datos, ids, auditoria):
    X, y = datos
    orden = np.argsort(y.to_numpy(), kind="stable")  # como un CSV agrupado por clase
    analisis = _validar(datos, ids, {"X_train": X.to_numpy()[orden].tolist(), "y_train": y.iloc[orden].tolist()})

    curvas = analisis["learning_curves"]
    assert len(curvas["train_sizes"]) == 10
    assert not np.isnan(curvas["validation_scores_mean"] + [curvas["max_gap"]]).any()


@pytest.mark.parametrize("sobreajuste, reducir, aumentar", [("posible", True, False), ("improbable", False, True)])
def test_no_se_pide_a_la_vez_reducir_y_aumentar_la_complejidad(ids, sobreajuste, reducir, aumentar):
    textos = " ".join(validacion_cruzada.generar_recomendaciones_avanzadas(
        {"overfitting": sobreajuste, "underfitting": "posible"}, {}, {"final_gap": 0.3}, **ids
    ))

    assert ("Reducir la complejidad" in textos) is reducir
    assert ("Aumentar la complejidad" in textos) is aumentar


def test_shap_explica_el_estimador_con_los_datos_escalados(datos, ids, monkeypatch, auditoria):
    X, y = datos
    modelo = make_pipeline(StandardScaler(), LogisticRegression()).fit(X.to_numpy(), y)
    recibido = []
    original = shap.Explainer

    def espiar(estimador, datos_shap, *args, **kwargs):
        recibido.append((estimador, datos_shap))
        return original(estimador, datos_shap, *args, **kwargs)

    monkeypatch.setattr(shap, "Explainer", espiar)

    tabla, _ = obtener_importancias_shap(modelo, X, **ids)

    funcion, fondo = recibido[0]
    assert funcion.__self__ is modelo[-1]
    assert np.abs(fondo.mean(axis=0)).max() < 0.5  # sin escalar, las medias serían 20 y 100
    assert set(tabla["feature"]) == {"temperatura", "presion"}
    assert "LogisticRegression" in auditoria[0]["detalles"]


def test_shap_pide_reentrenar_un_modelo_sin_escalado_guardado(datos, ids):
    X, y = datos

    with pytest.raises(ValueError, match="Volver a entrenar"):
        obtener_importancias_shap(clone(LogisticRegression()).fit(X, y), X, **ids)


def test_no_quedan_semillas_literales():
    literales = [
        archivo.name
        for carpeta in ("src", "pages")
        for archivo in (RAIZ / carpeta).rglob("*.py")
        if re.search(r"random_state\s*=\s*\d", archivo.read_text(encoding="utf-8"))
    ]

    assert literales == []


def _pagina(nombre, **estado):
    pagina = AppTest.from_file(str(PAGINAS / nombre), default_timeout=60)
    for clave, valor in {"usuario_id": 7, "id_sesion": "s", **estado}.items():
        pagina.session_state[clave] = valor
    return pagina.run()


def test_la_pagina_de_entrenamiento_usa_solo_las_predictoras_elegidas(datos, monkeypatch):
    X, y = datos
    recibido = {}

    def falso(X, y, **opciones):
        recibido.update(opciones, columnas=list(X.columns))
        raise RuntimeError("alcanza con ver qué recibe")

    monkeypatch.setattr(entrenador, "ejecutar_benchmarking", falso)
    monkeypatch.setattr(configurador, "guardar_configuracion_modelo", lambda *_, **__: None)
    config = {"variables_predictoras": ["presion"], "metrica_cv": "accuracy"}

    _pagina(
        "05_Entrenar_Modelos.py",
        df=X.assign(estado=y), variable_objetivo="estado", tipo_problema="clasificacion",
        configuracion_confirmada=("c",), paso_entrenamiento="ejecutar_entrenamiento",
        datos_pre_entrenamiento={
            "tipo_problema": "clasificacion", "test_size": 0.2, "var_objetivo": "estado",
            "config": config, "columnas_fecha": [],
        },
    )

    assert recibido["columnas"] == recibido["predictoras"] == ["presion"]
    assert recibido["metrica_cv"] == "accuracy"


@pytest.mark.parametrize("seleccion, avisa", [(["presion", "linea"], False), (["presion"], True)])
def test_explicar_solo_avisa_si_cambio_la_seleccion(datos, monkeypatch, seleccion, avisa):
    X, y = datos
    df = X[["presion"]].assign(linea=["norte", "sur"] * 50, estado=y)
    codificadas = preprocesamiento.preparar_datos_para_ml(df[["presion", "linea"]], "s", "u")
    modelo = make_pipeline(StandardScaler(), LogisticRegression()).fit(codificadas.to_numpy(), y)
    benchmarking = {
        "columnas_entrenamiento": list(codificadas.columns),
        "predictoras_seleccionadas": ["presion", "linea"],
    }
    monkeypatch.setattr(entrenador, "obtener_ultimo_benchmarking", lambda *_, **__: benchmarking)
    monkeypatch.setattr(entrenador, "cargar_modelo_entrenado",
                        lambda nombre=None, listar=False, **_: {"m": {}} if listar else modelo)

    pagina = _pagina(
        "09_Explicar_Modelo.py",
        df=df, variable_objetivo="estado", variables_predictoras=seleccion,
        modelo_recomendado={"modelo_recomendado": {"nombre": "m"}},
    )
    next(b for b in pagina.button if b.label == "Explicar modelo").click().run()

    assert not pagina.error
    assert any("Explicación generada" in mensaje.value for mensaje in pagina.success)
    assert any("difiere" in aviso.value for aviso in pagina.warning) == avisa


@pytest.mark.parametrize("extra, avisa", [({}, True), ({"X_train": [[1.0]], "y_train": [1]}, False)])
def test_la_pagina_avisa_cuando_solo_puede_validar_con_la_prueba(monkeypatch, extra, avisa):
    monkeypatch.setattr(entrenador, "obtener_ultimo_benchmarking", lambda **_: None)
    resultados = {
        "modelos_exitosos": [{"nombre": "m", "modelo_objeto": object()}], "tipo_problema": "regresion",
        "variable_objetivo": "y", "total_filas": 10, "X_test": [[1.0]], "y_test": [1], **extra,
    }

    pagina = _pagina("07_Validacion_Cruzada.py", resultados_benchmarking=resultados)

    assert not pagina.exception
    assert any("anterior y se valida con los datos de prueba" in i.value for i in pagina.info) is avisa
    assert [s.label for s in pagina.slider] == ["**Número de folds para CV:**", "**Puntos en curva de aprendizaje:**"]
    assert not pagina.selectbox or all("Métrica" not in s.label for s in pagina.selectbox)
