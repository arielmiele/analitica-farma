"""
Con qué se elige el mejor modelo (PEN-23): validación cruzada con la métrica del entrenamiento,
modelos sin puntaje, empates, y entrenamientos anteriores a esta regla.
"""
import json
import re
import zlib

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from src.modelos import criterios, entrenador, graficos_comparacion, tablas
from src.reportes import generador

NUEVO = {"tipo_problema": "clasificacion", "metrica_cv": "f1_macro"}


def _modelo(nombre, media, metrica="f1_macro", posicion=0):
    return {"nombre": nombre, "posicion_catalogo": posicion, "metricas": {},
            "puntajes_cv": {metrica: {"media": media, "std": 0.1}}}


def _nombres(modelos):
    return [m["nombre"] for m in modelos]


# ── Orden ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("sin_puntaje", [float("nan"), None])  # Supabase devuelve None donde había NaN
def test_los_modelos_sin_puntaje_van_al_final(sin_puntaje):
    modelos = [_modelo("sin", sin_puntaje), _modelo("bajo", 0.2), _modelo("alto", 0.8)]

    assert _nombres(criterios.ordenar(modelos, "f1_macro", NUEVO)) == ["alto", "bajo", "sin"]


@pytest.mark.parametrize("metrica", ["rmse", "mae"])
def test_en_los_errores_menos_es_mejor_y_sin_puntaje_sigue_ultimo(metrica):
    modelos = [_modelo("sin", float("nan"), metrica), _modelo("peor", 9.0, metrica), _modelo("mejor", 1.0, metrica)]

    assert _nombres(criterios.ordenar(modelos, metrica, {"tipo_problema": "regresion"})) == ["mejor", "peor", "sin"]


def test_los_empates_siguen_el_orden_del_catalogo_aunque_lleguen_en_otro():
    modelos = [_modelo("tercero", 0.3, posicion=2), _modelo("segundo", 0.1 + 0.2, posicion=1),  # 0.30000000000000004
               _modelo("primero", 0.3, posicion=0)]

    assert _nombres(criterios.ordenar(modelos, "f1_macro", NUEVO)) == ["primero", "segundo", "tercero"]


# ── Entrenamiento ────────────────────────────────────────────────────────────

@pytest.fixture
def sin_base(monkeypatch):
    monkeypatch.setattr(entrenador, "insertar_benchmarking_modelos", lambda *_: 7)
    monkeypatch.setattr(entrenador, "insertar_historial_ejecucion", lambda **_: 1)
    monkeypatch.setattr(entrenador, "serializar_modelos_benchmarking", lambda resultados, *_: resultados)


@pytest.fixture
def desbalanceados():
    """200 filas, 10% de fallas que se superponen con los lotes sanos."""
    rng = np.random.default_rng(3)
    y = np.array(["ok"] * 180 + ["falla"] * 20)
    X = pd.DataFrame({"presion": rng.normal(0, 1, 200) + (y == "falla") * 1.2, "peso": rng.normal(0, 1, 200)})
    return X, pd.Series(y, name="estado")


def _catalogo(monkeypatch, **modelos):
    monkeypatch.setattr(entrenador, "CLASSIFICATION_MODELS", modelos)


def test_gana_la_validacion_cruzada_aunque_otro_acierte_mas_en_la_prueba(desbalanceados, ids, sin_base, monkeypatch):
    """El que ignora la clase minoritaria tiene la mejor accuracy y ahora no gana, salvo que se la elija."""
    _catalogo(monkeypatch, Mayoria=DummyClassifier(), Balanceada=LogisticRegression(class_weight="balanced"))

    por_f1 = entrenador.ejecutar_benchmarking(*desbalanceados, **ids)
    por_accuracy = entrenador.ejecutar_benchmarking(*desbalanceados, metrica_cv="accuracy", **ids)

    prueba = {m["nombre"]: m["metricas"]["accuracy"] for m in por_f1["modelos_exitosos"]}
    assert prueba["Mayoria"] > prueba["Balanceada"]
    assert por_f1["mejor_modelo"]["nombre"] == "Balanceada"
    assert por_accuracy["mejor_modelo"]["nombre"] == "Mayoria"
    assert por_f1["regla_orden"]["etiqueta"] == "F1 macro (validación cruzada)"
    assert por_f1["regla_orden"]["valor"] == por_f1["mejor_modelo"]["metricas"]["cv_score_media"]


@pytest.mark.parametrize("tipo, scoring", [
    ("clasificacion", {"f1_macro": "f1_macro", "balanced_accuracy": "balanced_accuracy", "accuracy": "accuracy",
                       "precision_macro": "precision_macro"}),
    ("regresion", {"r2": "r2", "rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error"}),
])
def test_los_puntajes_son_los_de_scikit_learn(desbalanceados, ids, tipo, scoring):
    X, y = desbalanceados
    X = X.sample(frac=1, random_state=0)
    y = y[X.index] if tipo == "clasificacion" else 2 * X["presion"] + X["peso"] ** 2
    modelo = LogisticRegression() if tipo == "clasificacion" else LinearRegression()

    puntajes = entrenador.entrenar_modelo("m", modelo, X, y, X, y, tipo, **ids)["puntajes_cv"]

    assert set(puntajes) == set(criterios.CRITERIOS[tipo]) == set(scoring)
    for clave, nombre in scoring.items():
        por_pliegue = cross_val_score(modelo, X, y, cv=5, scoring=nombre)
        assert puntajes[clave]["media"] == pytest.approx(abs(por_pliegue.mean()))
        assert puntajes[clave]["std"] == pytest.approx(por_pliegue.std())


def _con_una_sola_falla():
    rng = np.random.default_rng(0)
    y = pd.Series(["ok"] * 39 + ["falla"], name="estado")
    return pd.DataFrame({"presion": rng.normal(size=40), "peso": rng.normal(size=40)}), y


def test_un_modelo_sin_puntaje_no_gana_y_se_avisa(ids, sin_base, monkeypatch):
    # La logística no admite el pliegue que se queda con una sola clase; el árbol sí
    _catalogo(monkeypatch, Logistica=LogisticRegression(), Arbol=DecisionTreeClassifier(random_state=0))

    resultados = entrenador.ejecutar_benchmarking(*_con_una_sola_falla(), **ids)

    assert _nombres(resultados["modelos_exitosos"]) == ["Arbol", "Logistica"]
    assert resultados["mejor_modelo"]["nombre"] == "Arbol"
    assert any("Sin puntaje de validación cruzada: Logistica." in a for a in resultados["avisos"])
    assert tablas.tabla_benchmarking(resultados)["Validación cruzada"].tolist()[1] == "sin puntaje"
    graficos_comparacion.grafico_ranking(resultados["modelos_exitosos"], "cv_score_media", "F1 macro", True)


def test_si_ninguno_tiene_puntaje_no_hay_mejor_modelo(ids, sin_base, monkeypatch, auditoria):
    _catalogo(monkeypatch, Logistica=LogisticRegression())

    resultados = entrenador.ejecutar_benchmarking(*_con_una_sola_falla(), **ids)

    assert resultados["mejor_modelo"] is None
    assert resultados["regla_orden"]["valor"] is None
    assert criterios.disponibles(resultados) == {}
    fin = next(r["detalles"] for r in auditoria if r["accion"] == "FIN_BENCHMARKING")
    assert "Mejor modelo: ninguno, por F1 macro (validación cruzada)" in fin


# ── Entrenamientos anteriores y reporte ──────────────────────────────────────

def _anterior():
    """Como se guardaba antes: accuracy de prueba, promedios ponderados y un solo puntaje de validación cruzada."""
    def modelo(nombre, accuracy, cv):
        return {"nombre": nombre, "tiempo_entrenamiento": 0.1, "metricas": {
            "accuracy": accuracy, "precision": 0.81, "recall": accuracy, "f1": 0.82,
            "cv_score_media": cv, "cv_score_std": 0.1}}
    modelos = [modelo("Ganaba", 0.95, 0.5), modelo("Otro", 0.9, 0.7)]
    return {"tipo_problema": "clasificacion", "variable_objetivo": "y", "metrica_cv": "f1_macro",
            "modelos_exitosos": modelos, "mejor_modelo": modelos[0]}


def test_un_entrenamiento_anterior_conserva_orden_y_rotulos():
    tabla = tablas.tabla_benchmarking(_anterior())

    assert tabla["Modelo"].tolist() == ["Ganaba", "Otro"]
    assert {"Precision pond.", "Recall pond.", "F1 pond."} <= set(tabla.columns)
    assert criterios.nombre_de_la_regla(_anterior()) == "Accuracy (prueba)"


def _texto_del_reporte(benchmarking):
    pdf = generador.generar_reporte_completo(
        calidad_datos={"mensaje": "-"}, benchmarking=benchmarking, interpretabilidad={"mensaje": "-"},
        modelo_seleccionado={"modelo_recomendado": benchmarking["modelos_exitosos"][0], "criterio_usado": "c"},
        nombre_dataset="lotes.csv", usuario="u", id_sesion="s",
    )["pdf_bytes"]
    partes = []
    for flujo in re.findall(rb"stream\n(.*?)\nendstream", pdf, re.DOTALL):
        try:
            partes += re.findall(rb"\((.*?)\) Tj", zlib.decompress(flujo))
        except zlib.error:
            continue  # las imágenes no son texto
    return b" ".join(partes).decode("latin-1").replace("\\", "")


def test_el_reporte_dice_por_que_gano_y_como_le_fue_en_la_prueba(desbalanceados, ids, sin_base, monkeypatch):
    _catalogo(monkeypatch, Vecinos=KNeighborsClassifier(), Logistica=LogisticRegression(class_weight="balanced"))
    resultados = entrenador.ejecutar_benchmarking(*desbalanceados, **ids)
    mejor = resultados["mejor_modelo"]

    texto = _texto_del_reporte(resultados)

    assert f"elegido por F1 macro (validacion cruzada) = {mejor['metricas']['cv_score_media']:.4f}" in texto
    assert f"F1 macro = {mejor['metricas']['f1_macro']:.4f}" in texto
    assert "Val. cruzada" in texto and "Recall macro" in texto


def test_el_reporte_de_un_entrenamiento_anterior_sigue_diciendo_accuracy():
    texto = _texto_del_reporte(_anterior())

    assert "'Ganaba', elegido por Accuracy (prueba) = 0.9500." in texto
    assert "F1 pond." in texto and "no intervinieron" not in texto


def test_lo_que_se_guarda_con_el_entrenamiento_es_json(desbalanceados, ids, sin_base, monkeypatch):
    _catalogo(monkeypatch, Logistica=LogisticRegression())
    resultados = entrenador.ejecutar_benchmarking(*desbalanceados, **ids)

    guardado = json.loads(json.dumps(
        {"regla_orden": resultados["regla_orden"], "puntajes": resultados["mejor_modelo"]["puntajes_cv"]}
    ))
    assert guardado["puntajes"] == resultados["mejor_modelo"]["puntajes_cv"]
