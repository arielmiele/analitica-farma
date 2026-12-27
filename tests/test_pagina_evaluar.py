"""Evaluar Modelos: sin predicciones inventadas y sin auditoría repetida."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from streamlit.testing.v1 import AppTest

from src.modelos import entrenador, evaluador, graficos_clasificacion, interpretaciones, modelo_serializer
from src.services import evaluacion

PAGINA = str(Path(__file__).parent.parent / "pages" / "Machine Learning" / "06_Evaluar_Modelos.py")


@pytest.fixture(autouse=True)
def sin_historial(monkeypatch):
    monkeypatch.setattr(evaluacion.modelos_db, "obtener_historial_ejecuciones", lambda **_: [])


def _resultados(tipo):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 2))
    if tipo == "clasificacion":
        y = (X[:, 0] > 0).astype(int)
        estimador = LogisticRegression().fit(X, y)
        metricas = dict.fromkeys(["accuracy", "precision", "recall", "f1"], 0.9)
    else:
        y = X @ [2.0, 1.0] + rng.normal(size=40)
        estimador = LinearRegression().fit(X, y)
        metricas = dict.fromkeys(["r2", "mse", "rmse", "mae"], 0.9)
    modelo = {"nombre": "m", "modelo_objeto": estimador, "tiempo_entrenamiento": 0.1,
              "metricas": {**metricas, "cv_score_media": 0.9, "cv_score_std": 0.1}}
    return {"tipo_problema": tipo, "variable_objetivo": "y", "timestamp": "2026-01-01",
            "modelos_exitosos": [modelo], "modelos_fallidos": [], "mejor_modelo": modelo,
            "X_test": X.tolist(), "y_test": y.tolist()}


def _pagina(resultados=None):
    pagina = AppTest.from_file(PAGINA, default_timeout=60)
    pagina.session_state["usuario_id"] = 7
    pagina.session_state["id_sesion"] = "s"
    if resultados:
        pagina.session_state["resultados_benchmarking"] = resultados
    return pagina.run()


_PESTANAS = {
    "clasificacion": ["Matriz de Confusión", "Curva ROC", "Precision-Recall", "Comparar Modelos"],
    "regresion": ["Gráfico de Residuos", "Comparación de Distribuciones", "Comparar Modelos"],
}


def _ir_a(pagina, tipo, pestana):
    pagina.session_state[f"pestana_{tipo}"] = pestana
    pagina.run()
    assert not pagina.exception and not pagina.error


def _recorrer(pagina, tipo, leer):
    """Lo que `leer` encuentra en cada pestaña: solo se dibuja la que se ve."""
    leido = {}
    for pestana in _PESTANAS[tipo]:
        _ir_a(pagina, tipo, pestana)
        leido[pestana] = leer(pagina)
    return leido


def _imagenes(pagina):
    return len(pagina.get("image"))


@pytest.mark.parametrize("tipo, graficos", [("clasificacion", [2, 2, 2, 2]), ("regresion", [2, 2, 2])])
def test_se_dibuja_todo_y_al_redibujar_no_se_repite_la_auditoria(auditoria, tipo, graficos):
    pagina = _pagina(_resultados(tipo))

    assert not pagina.exception and not pagina.error
    # Las métricas del modelo y el gráfico de la pestaña que se ve
    assert list(_recorrer(pagina, tipo, _imagenes).values()) == graficos
    assert [r["accion"] for r in auditoria].count("EVALUAR_MODELO") == 1
    assert not [r["accion"] for r in auditoria if r["accion"].startswith("ERROR")]

    auditoria.clear()
    _recorrer(pagina, tipo, _imagenes)

    assert auditoria == []


def test_solo_se_calcula_la_pestana_que_se_ve(monkeypatch):
    generados = []
    for nombre in ("generar_matriz_confusion", "generar_curva_roc", "generar_curva_precision_recall", "comparar_modelos_roc"):
        original = getattr(graficos_clasificacion, nombre)
        monkeypatch.setattr(graficos_clasificacion, nombre,
                            lambda *a, _n=nombre, _f=original, **k: generados.append(_n) or _f(*a, **k))

    pagina = _pagina(_resultados("clasificacion"))
    assert generados == ["generar_matriz_confusion"]

    generados.clear()
    _ir_a(pagina, "clasificacion", "Curva ROC")
    assert generados == ["generar_curva_roc"]


def test_los_modelos_a_comparar_siguen_al_volver_y_se_proponen_de_nuevo_con_otro_modelo():
    resultados = _resultados("clasificacion")
    resultados["modelos_exitosos"].append({**resultados["modelos_exitosos"][0], "nombre": "otro"})
    pagina = _pagina(resultados)
    _ir_a(pagina, "clasificacion", "Comparar Modelos")
    assert pagina.multiselect[0].value == ["m"]
    pagina.multiselect[0].select("otro").run()

    _ir_a(pagina, "clasificacion", "Curva ROC")
    _ir_a(pagina, "clasificacion", "Comparar Modelos")
    assert pagina.multiselect[0].value == ["m", "otro"]

    next(s for s in pagina.selectbox if s.label == "Modelo a evaluar:").select("otro").run()
    assert pagina.multiselect[0].value == ["otro"]


@pytest.mark.parametrize("tipo", ["clasificacion", "regresion"])
def test_sin_modelo_no_se_inventan_predicciones(tipo):
    resultados = _resultados(tipo)
    del resultados["modelos_exitosos"][0]["modelo_objeto"]

    pagina = _pagina(resultados)

    assert not pagina.exception
    assert len(pagina.get("image")) == 1  # solo las métricas guardadas
    assert not pagina.tabs
    assert any("no se muestran gráficos" in w.value for w in pagina.warning)


def _con_nombres(resultados, nombres):
    """Como los guarda el benchmarking: el objetivo codificado como 0, 1 y los nombres originales aparte."""
    return {**resultados, "clases": nombres, "tiene_label_encoder": True}


def test_las_clases_se_muestran_con_sus_nombres_y_no_con_su_codigo():
    resultados = _con_nombres(_resultados("clasificacion"), ["ok", "falla"])
    modelo = resultados["modelos_exitosos"][0]

    datos = evaluacion.datos_de_prueba(resultados, modelo)

    assert list(datos["clases"]) == [0, 1]  # las etiquetas no cambian: indexan predict_proba
    assert datos["nombres"] == ["ok", "falla"]


def test_sin_nombres_guardados_se_muestra_la_etiqueta():
    resultados = _resultados("clasificacion")  # benchmarkings anteriores no guardaban los nombres

    datos = evaluacion.datos_de_prueba(resultados, resultados["modelos_exitosos"][0])

    assert datos["nombres"] == ["0", "1"]


@pytest.mark.parametrize("normalizacion, aclara", [("Sin normalizar", False), ("Normalizar por filas", True)])
def test_la_interpretacion_usa_conteos_y_nombres_aunque_el_grafico_este_normalizado(normalizacion, aclara):
    pagina = _pagina(_con_nombres(_resultados("clasificacion"), ["ok", "falla"]))

    pagina.selectbox(key="matriz_normalizacion").select(normalizacion).run()

    texto = " ".join(m.value for m in pagina.markdown)
    assert "**ok**" in texto and "**falla**" in texto and "**Clase 0**" not in texto
    # Con conteos, los verdaderos positivos son casos enteros; con proporciones serían 0 o 1
    verdaderos = [int(linea.split(": ")[1]) for linea in texto.splitlines() if "Verdaderos Positivos" in linea]
    assert sum(verdaderos) > 2
    assert "Exactitud Global**: 0.9" in texto or "Exactitud Global**: 1.0" in texto
    assert ("El texto usa conteos; el gráfico muestra proporciones." in [c.value for c in pagina.caption]) is aclara


def _con_una_clase_solo_predicha():
    """Tres clases; el test no tiene la 1, pero el modelo la predice."""
    resultados = _con_nombres(_resultados("clasificacion"), ["a", "b", "c"])
    rng = np.random.default_rng(1)
    X = rng.normal(size=(90, 2))
    estimador = LogisticRegression().fit(X, np.digitize(X[:, 0], [-0.5, 0.5]))
    predichas = estimador.predict(X)
    assert 1 in predichas
    resultados["modelos_exitosos"][0]["modelo_objeto"] = estimador
    return {**resultados, "X_test": X.tolist(), "y_test": np.where(predichas == 1, 0, predichas).tolist()}


def test_la_matriz_muestra_la_clase_que_el_modelo_predice_y_el_test_no_tiene():
    resultados = _con_una_clase_solo_predicha()

    datos = evaluacion.datos_de_prueba(resultados, resultados["modelos_exitosos"][0])

    assert list(datos["etiquetas_matriz"]) == [0, 1, 2]
    assert datos["nombres_matriz"] == ["a", "b", "c"]
    assert datos["nombres"] == ["a", "b", "c"]  # las curvas usan las clases del modelo


def test_el_grafico_y_el_texto_de_la_matriz_nombran_la_clase_que_solo_se_predice(ids, auditoria):
    resultados = _con_una_clase_solo_predicha()
    datos = evaluacion.datos_de_prueba(resultados, resultados["modelos_exitosos"][0])
    etiquetas, nombres = datos["etiquetas_matriz"], datos["nombres_matriz"]

    figura = graficos_clasificacion.generar_matriz_confusion(
        datos["y_test"], datos["y_pred"], clases=nombres, etiquetas=etiquetas, **ids
    )
    conteos = evaluador.calcular_matriz_confusion_detallada(datos["y_test"], datos["y_pred"], etiquetas=etiquetas, id_sesion="s", usuario=7)
    texto = interpretaciones.generar_interpretacion_matriz_confusion(conteos, nombres)

    assert [t.get_text() for t in figura.axes[0].get_xticklabels()] == ["a", "b", "c"]
    assert all(f"**{nombre}**" in texto for nombre in nombres)
    assert not [r for r in auditoria if r["accion"].startswith("ERROR")]


def _tres_clases(en_el_test):
    """Un modelo que conoce tres clases, evaluado con un test que tiene solo las indicadas."""
    resultados = _con_nombres(_resultados("clasificacion"), ["a", "b", "c"])
    X = np.random.default_rng(1).normal(size=(90, 2))
    y = np.digitize(X[:, 0], [-0.5, 0.5])
    resultados["modelos_exitosos"][0]["modelo_objeto"] = LogisticRegression().fit(X, y)
    filas = np.isin(y, en_el_test)
    return {**resultados, "X_test": X[filas].tolist(), "y_test": y[filas].tolist()}


@pytest.mark.parametrize("en_el_test, sin_curva", [([0, 1, 2], None), ([0, 2], "b"), ([0, 1], "c")])
def test_en_multiclase_la_pagina_no_falla_ni_ensucia_la_auditoria(auditoria, en_el_test, sin_curva):
    pagina = _pagina(_tres_clases(en_el_test))

    assert not pagina.exception and not pagina.error
    leido = _recorrer(pagina, "clasificacion", lambda p: (
        _imagenes(p),
        any("solo está disponible en clasificación binaria" in i.value for i in p.info),
        [c.value for c in p.caption if c.value.startswith("Sin curva para")],
    ))
    nota = [f"Sin curva para {sin_curva}: no hay casos en los datos de prueba."] if sin_curva else []
    assert leido == {
        "Matriz de Confusión": (2, False, []),
        "Curva ROC": (2, False, nota),
        "Precision-Recall": (2, False, nota),
        "Comparar Modelos": (1, True, []),
    }
    assert not [r["accion"] for r in auditoria if r["accion"].startswith(("ERROR", "WARNING"))]

    auditoria.clear()
    _recorrer(pagina, "clasificacion", _imagenes)

    assert auditoria == []


def test_con_una_sola_clase_en_el_test_se_avisa_en_lugar_de_dibujar(auditoria):
    resultados = _resultados("clasificacion")
    filas = [i for i, y in enumerate(resultados["y_test"]) if y == 0]
    resultados.update({c: [resultados[c][i] for i in filas] for c in ("X_test", "y_test")})

    pagina = _pagina(resultados)

    assert not pagina.exception and not pagina.error
    leido = _recorrer(pagina, "clasificacion", lambda p: (
        _imagenes(p), sum("casos de las dos clases" in w.value for w in p.warning)
    ))
    assert list(leido.values()) == [(2, 0), (1, 1), (1, 1), (1, 1)]
    assert not [r["accion"] for r in auditoria if r["accion"].startswith(("ERROR", "WARNING"))]


def test_listar_los_modelos_no_los_carga(monkeypatch, auditoria):
    guardado = {"modelos_exitosos": [{"nombre": "m", "modelo_serializado": "x", "tiene_modelo_objeto": True}]}
    monkeypatch.setattr(entrenador, "obtener_ultimo_benchmarking", lambda **_: guardado)
    monkeypatch.setattr(modelo_serializer, "deserializar_modelo", lambda *_, **__: pytest.fail("no debe cargar"))

    assert list(entrenador.cargar_modelo_entrenado(listar=True)) == ["m"]
    assert auditoria == []


def test_solo_se_listan_los_benchmarkings_del_usuario(monkeypatch):
    recibido = {}
    monkeypatch.setattr(evaluacion.evaluador, "listar_benchmarkings",
                        lambda limite, id_usuario: recibido.update(id_usuario=id_usuario) or [])

    pagina = _pagina()

    assert recibido == {"id_usuario": 7}
    assert any("No hay benchmarkings previos" in i.value for i in pagina.info)


def test_redibujar_explicar_modelo_no_vuelve_a_cargar_modelos(monkeypatch, auditoria):
    guardado = {"modelos_exitosos": [{"nombre": "m", "modelo_serializado": "x", "tiene_modelo_objeto": True}]}
    monkeypatch.setattr(entrenador, "obtener_ultimo_benchmarking", lambda **_: guardado)
    pagina = AppTest.from_file(PAGINA.replace("06_Evaluar_Modelos", "09_Explicar_Modelo"), default_timeout=60)
    pagina.session_state["usuario_id"] = 7
    pagina.session_state["df"] = pd.DataFrame({"a": [1, 2], "y": [0, 1]})
    pagina.session_state["variable_objetivo"] = "y"
    pagina.session_state["modelo_recomendado"] = {"modelo_recomendado": {"nombre": "m"}}
    pagina.run()
    auditoria.clear()

    pagina.run()

    assert not pagina.exception
    assert auditoria == []
