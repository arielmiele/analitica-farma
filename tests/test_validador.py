"""Caracterización de src/datos/validador.py."""
import pandas as pd
import pytest

from src.datos.validador import (
    identificadores_de_texto,
    problemas,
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


def test_fechas_sin_columnas_candidatas(ids, auditoria):
    df = pd.DataFrame({"peso": [1.0, 2.0]})

    assert validar_fechas(df, **ids) == []
    assert [r["accion"] for r in auditoria] == ["INFO_VALIDACION_FECHAS"]


def test_fechas_validas_sugiere_derivar_variables(ids):
    df = pd.DataFrame({"fecha": ["2024-01-01", "2024-01-01", "2024-02-01", "2024-02-01", "2024-03-01"] * 2})

    errores = validar_fechas(df, **ids)

    assert len(errores) == 1
    assert "válida para ML" in errores[0]["mensaje"]
    assert problemas(errores) == []  # es una sugerencia


def test_una_columna_sin_fechas_legibles_no_se_revisa_aunque_se_llame_fecha(ids):
    assert validar_fechas(pd.DataFrame({"fecha": ["x", "y", "99/99/9999"]}), **ids) == []


def test_un_numero_de_mes_no_es_una_fecha(ids):
    assert validar_fechas(pd.DataFrame({"mes": [1, 2, 3, 4]}), **ids) == []


def test_casi_fecha_avisa_los_valores_que_no_se_leen(ids):
    df = pd.DataFrame({"alta": ["25/03/2024"] * 9 + ["99/99/9999"]})

    errores = validar_fechas(df, **ids)

    assert "1 de 10 no se leen" in _mensajes(errores)
    assert errores[0]["ejemplos"] == ["99/99/9999"]
    assert validar_tipos_datos(df, **ids) == []  # no se ofrece una conversión que fallaría


@pytest.mark.parametrize("fechas, ambigua", [
    (["05/03/2024", "07/04/2024"], True),
    (["05/03/2024", "25/03/2024"], False),  # solo puede ser día/mes
    (["05/05/2024", "07/07/2024"], False),  # da lo mismo de las dos formas
    (["2024-03-05", "2024-04-07"], False),
])
def test_solo_las_fechas_ambiguas_llevan_nota_y_no_cuenta_como_problema(ids, fechas, ambigua):
    errores = validar_fechas(pd.DataFrame({"alta": fechas}), **ids)

    notas = [e for e in errores if "día/mes" in e["mensaje"]]
    assert bool(notas) is ambigua
    assert not any(e in problemas(errores) for e in notas)


def test_la_deteccion_de_fechas_no_depende_de_una_muestra_al_azar(ids):
    df = pd.DataFrame({"alta": ["2024-01-05"] * 200 + ["lote-7"]})

    assert all(validar_tipos_datos(df, **ids) == [] for _ in range(5))


def test_un_texto_casi_sin_repetidos_es_un_identificador():
    lotes = [f"L{i}" for i in range(99)] + ["L0"]  # un lote cargado dos veces
    df = pd.DataFrame({
        "lote": lotes,
        "linea": ["norte", "sur"] * 50,
        "fecha": pd.date_range("2025-01-01", periods=100).strftime("%Y-%m-%d"),
        "medicion": range(100),
    })

    assert identificadores_de_texto(df) == ["lote"]


def test_las_filas_repetidas_no_esconden_un_identificador():
    df = pd.DataFrame({"lote": [f"L{i}" for i in range(30)], "x": range(30)})

    assert identificadores_de_texto(pd.concat([df, df])) == ["lote"]


def test_con_pocas_filas_no_se_marca_ningun_identificador():
    assert identificadores_de_texto(pd.DataFrame({"nombre": ["a", "b", "c"]})) == []
