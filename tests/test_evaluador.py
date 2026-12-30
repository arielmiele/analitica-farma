"""Métricas de evaluación e interpretaciones, con valores que se pueden calcular a mano."""
import numpy as np
import pytest

from src.modelos import evaluador, interpretaciones


class _Predice:
    def __init__(self, valores):
        self.valores = np.array(valores)

    def predict(self, X):
        return self.valores


class _Falla:
    def predict(self, X):
        raise ValueError("columnas distintas")


IDS = {"id_sesion": "s", "usuario": "u"}
X = np.zeros((4, 1))
REAL = [1.0, 2.0, 3.0, 4.0]


def test_metricas_de_regresion():
    tabla = evaluador.comparar_metricas_regresion({"m": {"modelo": _Predice([1, 2, 3, 8])}}, X, REAL, **IDS)

    assert tabla["m"].to_dict() == pytest.approx({"R²": -2.2, "MSE": 4.0, "RMSE": 2.0, "MAE": 1.0})


@pytest.mark.parametrize("normalizar, esperada", [
    (None, [[1, 1], [0, 2]]),
    ("true", [[0.5, 0.5], [0, 1]]),
])
def test_matriz_de_confusion(normalizar, esperada):
    matriz = evaluador.calcular_matriz_confusion_detallada([0, 0, 1, 1], [0, 1, 1, 1], normalizar, **IDS)

    assert matriz.tolist() == esperada


def test_la_matriz_de_confusion_incluye_una_clase_que_solo_se_predice():
    # La clase 1 no está en los datos reales, pero el modelo la predice dos veces
    matriz = evaluador.calcular_matriz_confusion_detallada([0, 0, 2, 2], [0, 1, 2, 1], etiquetas=[0, 1, 2], **IDS)

    assert matriz.tolist() == [[1, 1, 0], [0, 0, 0], [0, 1, 1]]


def test_curva_roc_binaria_usa_la_probabilidad_de_la_segunda_clase():
    positiva = np.array([0.1, 0.4, 0.35, 0.8])

    curva = evaluador.calcular_curvas_roc_completas([0, 0, 1, 1], np.column_stack([1 - positiva, positiva]), [0, 1], **IDS)

    assert curva["es_multiclase"] is False
    assert curva["auc_valor"] == pytest.approx(0.75)


def test_curva_roc_multiclase_da_un_auc_por_clase():
    reales = [0, 1, 2, 0, 1, 2]

    curvas = evaluador.calcular_curvas_roc_completas(reales, np.eye(3)[reales], [0, 1, 2], **IDS)

    assert curvas["aucs_por_clase"] == [1.0, 1.0, 1.0]
    assert set(curvas["curvas_roc"]) == {"0", "1", "2"}


@pytest.mark.parametrize("clases, reales, posiciones", [
    ([0, 1], [0, 1, 1], [1]),
    ([0, 1], [0, 0, 0], []),           # el test no tiene la clase positiva
    ([0, 1], [1, 1, 1], []),           # ni nada contra qué compararla
    ([0, 1], [0, 1, 2], [1]),          # la 2 no la conoce el modelo: cuenta como negativa
    ([0, 1, 2], [0, 2, 0], [0, 2]),
    ([0, 1, 2], [1, 1, 1], []),
])
def test_solo_tienen_curva_las_clases_con_casos_a_favor_y_en_contra(clases, reales, posiciones):
    assert evaluador.posiciones_con_curva(reales, clases) == posiciones


def test_curva_roc_con_una_clase_ausente_usa_la_columna_de_cada_clase():
    reales = [0, 2, 3, 0, 2, 3]  # la 1 está en el modelo y no en el test

    curvas = evaluador.calcular_curvas_roc_completas(reales, np.eye(4)[reales], [0, 1, 2, 3], **IDS)

    assert curvas["aucs_por_clase"] == [1.0, 1.0, 1.0]
    assert set(curvas["curvas_roc"]) == {"0", "2", "3"}


def test_la_comparacion_de_regresion_omite_el_modelo_que_no_predice(auditoria):
    modelos = {"bueno": {"modelo": _Predice(REAL)}, "roto": {"modelo": _Falla()}}

    datos = evaluador.generar_datos_grafico_comparacion_regresion(modelos, X, REAL, **IDS)

    assert list(datos["dataframe"].columns) == ["Real", "bueno"]
    assert datos["rango_referencia"] == {"min": 1.0, "max": 4.0}
    assert list(datos["datos_modelos"]) == ["bueno"]
    assert [r["accion"] for r in auditoria] == ["ERROR_PREDICCION_MODELO_REGRESION"]


def test_la_interpretacion_de_la_matriz_dice_lo_que_mas_cuesta():
    texto = interpretaciones.generar_interpretacion_matriz_confusion(np.array([[1, 1], [0, 2]]), ["ok", "falla"])

    assert "**3 de 4** casos (0.75)" in texto
    assert "**ok**: reconoce 1 de 2 (recall 0.50)" in texto
    assert "**ok** predicho como **falla** (1)" in texto


def test_las_metricas_por_clase_no_dividen_por_cero():
    tabla = interpretaciones.metricas_por_clase(np.array([[2, 0, 0], [1, 0, 0], [0, 0, 0]]), ["a", "b", "c"])

    assert list(tabla["Casos"]) == [2, 1, 0]
    assert list(tabla["Precisión"].round(2)) == [0.67, 0.0, 0.0]
    assert list(tabla["Recall"]) == [1.0, 0.0, 0.0]


def test_sin_errores_la_interpretacion_no_inventa_una_confusion():
    texto = interpretaciones.generar_interpretacion_matriz_confusion(np.array([[2, 0], [0, 3]]), ["ok", "falla"])

    assert "**5 de 5**" in texto and "No confunde" in texto


@pytest.mark.parametrize("auc, calificacion", [(0.95, "excelente"), (0.75, "aceptable"), (0.5, "deficiente")])
def test_la_interpretacion_del_auc(auc, calificacion):
    assert f"**{calificacion}**" in interpretaciones.generar_interpretacion_curva_roc(auc)


def test_la_interpretacion_de_residuos_avisa_el_sesgo():
    residuos = np.random.default_rng(0).normal(loc=5, scale=1, size=100)

    texto = interpretaciones.generar_interpretacion_residuos(residuos, np.arange(100))

    assert "**subestimar**" in texto


@pytest.mark.parametrize("crece, esperado", [(False, "**No hay evidencia"), (True, "Hay **evidencia")])
def test_la_heterocedasticidad_se_mide_a_lo_largo_de_las_predicciones(crece, esperado):
    rng = np.random.default_rng(0)
    predicciones = rng.uniform(40, 60, 200)
    desviacion = (predicciones - 38) / 6 if crece else 2
    residuos = rng.normal(0, desviacion, 200)

    texto = interpretaciones.generar_interpretacion_residuos(residuos, predicciones)

    assert f"{esperado} de heterocedasticidad**" in texto
