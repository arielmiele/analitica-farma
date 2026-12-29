"""
Reproducibilidad (PEN-24): con los mismos datos y configuración, dos entrenamientos dan lo mismo,
también si las predictoras se eligieron en otro orden. Se entrena el catálogo completo y se exige
igualdad exacta. Quedan fuera los tiempos, la fecha y hora y el id, que cambian siempre.
"""
import numpy as np
import pandas as pd
import pytest

from src.modelos import entrenador


@pytest.fixture(autouse=True)
def sin_base(monkeypatch):
    monkeypatch.setattr(entrenador, "insertar_benchmarking_modelos", lambda *_: 7)
    monkeypatch.setattr(entrenador, "insertar_historial_ejecucion", lambda **_: 1)
    monkeypatch.setattr(entrenador, "serializar_modelos_benchmarking", lambda resultados, *_: resultados)


def _datos(tipo_problema):
    """Con lo que podría variar: valores repetidos, muchas categorías, una fecha y faltantes."""
    filas = 120
    rng = np.random.default_rng(0)
    X = pd.DataFrame({
        "temperatura": rng.normal(20, 3, filas).round(0),
        "presion": rng.normal(100, 10, filas).round(0),
        "ph": rng.normal(7, 0.3, filas).round(1),
        "linea": rng.choice([f"L{i:02d}" for i in range(14)], filas),
        "alta": pd.date_range("2024-01-01", periods=filas).strftime("%d/%m/%Y"),
    })
    X.loc[::9, "ph"] = np.nan
    rendimiento = 2 * X["temperatura"] + 0.3 * X["presion"] + rng.normal(0, 4, filas)
    if tipo_problema == "regresion":
        return X, rendimiento.rename("rendimiento")
    clases = np.array(["ok", "revisar", "falla"])
    cortes = rendimiento.quantile([0.6, 0.85]).to_numpy()
    return X, pd.Series(clases[np.digitize(rendimiento, cortes)], name="estado")


def _lo_que_debe_repetirse(resultados):
    X_test = resultados["X_test"]
    modelos = {}
    for modelo in resultados["modelos_exitosos"]:
        ajustado = modelo["modelo_objeto"]
        modelos[modelo["nombre"]] = {
            "metricas": modelo["metricas"],
            "puntajes_cv": modelo["puntajes_cv"],
            "predicciones": ajustado.predict(X_test).tolist(),
            "probabilidades": ajustado.predict_proba(X_test).tolist() if hasattr(ajustado, "predict_proba") else None,
        }
    return {
        "ranking": list(modelos),
        "fallidos": [m["nombre"] for m in resultados["modelos_fallidos"]],
        "mejor": resultados["mejor_modelo"]["nombre"],
        "regla_orden": resultados["regla_orden"],
        "columnas": resultados["columnas_entrenamiento"],
        "id_dataset": resultados["id_dataset"],
        "modelos": modelos,
    }


@pytest.mark.parametrize("tipo_problema", ["clasificacion", "regresion"])
def test_dos_entrenamientos_iguales_dan_lo_mismo(ids, tipo_problema):
    X, y = _datos(tipo_problema)

    def entrenar(predictoras):
        return _lo_que_debe_repetirse(
            entrenador.ejecutar_benchmarking(predictoras, y, tipo_problema=tipo_problema, **ids)
        )

    primero = entrenar(X)
    repetido = entrenar(X.copy())
    en_otro_orden = entrenar(X[["linea", "ph", "alta", "presion", "temperatura"]])

    assert primero["fallidos"] == []
    assert repetido == primero
    # Comparado por partes: si falla, dice qué cambió
    for clave, valor in primero.items():
        assert en_otro_orden[clave] == valor, clave
