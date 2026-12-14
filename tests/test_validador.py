"""Caracterización de src/datos/validador.py."""
import pandas as pd
import pytest

from src.datos.validador import (
    es_posible_fecha,
    validar_estructura,
    validar_fechas,
    validar_tipos_datos,
    validar_variable_objetivo,
)


def _mensajes(errores):
    return " | ".join(e["mensaje"] for e in errores)


@pytest.mark.parametrize(
    "valores, tipo_problema, valida, fragmento",
    [
        ([1.0, 2.0, 3.0, 4.0], "regresion", True, "válida"),
        (["a", "b", "a", "b"], "regresion", False, "no es numérica"),
        ([5.0, 5.0, 5.0, 5.0], "regresion", False, "constante"),
        (["a", "b", "a", "b"], "clasificacion", True, "válida"),
        (["a", "a", "a", "a"], "clasificacion", False, "solo tiene una clase"),
        (list(range(11)), "clasificacion", False, "11 clases"),
        (["a"] * 199 + ["b"], "clasificacion", False, "muy pocos ejemplos"),
        ([1.0, None, None, 2.0], "regresion", False, "valores nulos"),
    ],
)
def test_validar_variable_objetivo(ids, valores, tipo_problema, valida, fragmento):
    df = pd.DataFrame({"objetivo": valores})

    resultado, mensaje = validar_variable_objetivo(df, "objetivo", tipo_problema, **ids)

    assert resultado is valida
    assert fragmento in mensaje


def test_objetivo_con_pocos_nulos_es_valido_y_se_audita(ids, auditoria):
    df = pd.DataFrame({"objetivo": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, None]})

    valida, _ = validar_variable_objetivo(df, "objetivo", "regresion", **ids)

    assert valida
    assert [r["accion"] for r in auditoria] == ["ADVERTENCIA_VARIABLE_OBJETIVO_NULOS"]


@pytest.mark.parametrize(
    "configuracion, valida, fragmento",
    [
        ({"tipo_problema": "regresion", "variable_objetivo": "y", "variables_predictoras": ["x"]}, True, "es válida"),
        ({"tipo_problema": "regresion", "variable_objetivo": "y"}, False, "incompleta"),
        ({"tipo_problema": "regresion", "variable_objetivo": "y", "variables_predictoras": ["z"]}, False, "'z' no existe"),
        ({"tipo_problema": "regresion", "variable_objetivo": "z", "variables_predictoras": ["x"]}, False, "'z' no existe"),
    ],
)
def test_validar_estructura(ids, configuracion, valida, fragmento):
    df = pd.DataFrame({"x": [1, 2, 3, 4], "y": [2.0, 4.0, 6.0, 8.0]})

    resultado, mensaje = validar_estructura(df, configuracion, **ids)

    assert resultado is valida
    assert fragmento in mensaje


def test_tipos_detecta_numerica_con_pocas_categorias(ids):
    df = pd.DataFrame({"linea": [1, 2, 3] * 40})

    errores = validar_tipos_datos(df, **ids)

    assert [e["columna"] for e in errores] == ["linea"]
    assert "categórica" in errores[0]["mensaje"]


def test_tipos_detecta_numeros_y_fechas_guardados_como_texto(ids):
    df = pd.DataFrame(
        {
            "peso": ["1.5", "2.5", "3.5"],
            "elaboracion": ["2024-01-05", "2024-02-06", "2024-03-07"],
            "operador": ["ana", "luis", "eva"],
        }
    )

    errores = validar_tipos_datos(df, **ids)

    assert {e["columna"] for e in errores} == {"peso", "elaboracion"}
    assert "solo valores numéricos" in _mensajes([e for e in errores if e["columna"] == "peso"])
    assert "fechas" in _mensajes([e for e in errores if e["columna"] == "elaboracion"])


@pytest.mark.parametrize(
    "texto, esperado",
    [
        ("2024-01-31", True),
        ("31/01/2024", True),
        ("5 March 2024", True),
        ("99/99/9999", True),  # solo mira la forma, no si la fecha existe
        ("lote-7", False),
    ],
)
def test_es_posible_fecha(texto, esperado):
    assert es_posible_fecha(texto) is esperado


def test_fechas_sin_columnas_candidatas(ids, auditoria):
    df = pd.DataFrame({"peso": [1.0, 2.0]})

    assert validar_fechas(df, **ids) == []
    assert [r["accion"] for r in auditoria] == ["INFO_VALIDACION_FECHAS"]


def test_fechas_validas_sugiere_derivar_variables(ids):
    df = pd.DataFrame({"fecha": ["2024-01-01", "2024-01-01", "2024-02-01", "2024-02-01", "2024-03-01"] * 2})

    errores = validar_fechas(df, **ids)

    assert len(errores) == 1
    assert "válida para ML" in errores[0]["mensaje"]


def test_fechas_no_convertibles(ids):
    df = pd.DataFrame({"fecha": ["x", "y", "z"]})

    mensajes = _mensajes(validar_fechas(df, **ids))

    assert "Más del 20%" in mensajes
    assert "Ningún valor es convertible" in mensajes


def test_fechas_interpreta_un_numero_de_mes_como_fecha_de_1970(ids):
    """Comportamiento actual dudoso: ver hallazgos en docs/REFACTOR.md."""
    df = pd.DataFrame({"mes": [1, 2, 3, 4]})

    assert "poca variabilidad temporal" in _mensajes(validar_fechas(df, **ids))
