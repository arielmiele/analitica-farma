"""Caracterización de src/datos/transformador.py."""
import pandas as pd
import pytest

from src.datos.transformador import (
    TIPO_POR_OPCION,
    convertir_unidades,
    corregir_tipo_datos,
    estandarizar_fechas,
    extraer_variables_fecha,
)
from src.datos.validador import validar_tipos_datos


def test_toda_opcion_del_validador_tiene_traduccion(ids):
    """Si cambia el texto de una opción en el validador, la pantalla dejaría de aplicarla."""
    df = pd.DataFrame(
        {
            "codigo": [1, 2, 3] * 40,
            "peso": ["1.5", "2.5", "3.5"] * 40,
            "alta": ["2024-01-05", "2024-02-06", "2024-03-07"] * 40,
        }
    )

    opciones = {o for error in validar_tipos_datos(df, **ids) for o in error["opciones"]}
    conversiones = {o for o in opciones if not o.startswith("Mantener")}

    assert conversiones == set(TIPO_POR_OPCION)


@pytest.mark.parametrize(
    "valores, esperado",
    [
        (["2024-03-05"], ["2024-03-05"]),
        (["05/03/2024", "25/03/2024"], ["2024-03-05", "2024-03-25"]),  # día/mes
        (["03/25/2024", "03/05/2024"], ["2024-03-25", "2024-03-05"]),  # solo sirve mes/día
        (["5 March 2024"], ["2024-03-05"]),
        (["05-03-2024", None], ["2024-03-05", None]),
    ],
)
def test_convertir_a_fecha_devuelve_fechas_reales(ids, valores, esperado):
    resultado = corregir_tipo_datos(pd.DataFrame({"col": valores}), "col", "datetime", **ids)

    assert pd.api.types.is_datetime64_any_dtype(resultado["col"])
    assert [None if pd.isna(v) else v.strftime("%Y-%m-%d") for v in resultado["col"]] == esperado


@pytest.mark.parametrize("valores", [["05/03/2024", "lote-7"], ["25/03/2024", "03/25/2024"]])
def test_convertir_a_fecha_no_vacia_valores_en_silencio(ids, auditoria, valores):
    df = pd.DataFrame({"col": valores})

    with pytest.raises(ValueError, match="formato"):
        corregir_tipo_datos(df, "col", "datetime", **ids)

    assert "ERROR_TRANSFORMACION" in [r["accion"] for r in auditoria]


def test_convertir_a_categoria(ids):
    resultado = corregir_tipo_datos(pd.DataFrame({"col": [1, 2, 1]}), "col", "category", **ids)

    assert resultado["col"].cat.categories.tolist() == [1, 2]


@pytest.mark.parametrize(
    "valores, tipo, metodo, esperado",
    [
        (["1", "2", "x"], "int", "auto", [1, 2, None]),
        (["1.5", "x"], "float", "auto", [1.5, None]),
        (["12.5 mg", "7 mg"], "float", "forzar", [12.5, 7.0]),
        ([1, 2], "str", "auto", ["1", "2"]),
        (["si", "No", "quizas"], "bool", "inferir", [True, False, None]),
    ],
)
def test_corregir_tipo_datos(ids, valores, tipo, metodo, esperado):
    df = pd.DataFrame({"col": valores})

    resultado = corregir_tipo_datos(df, "col", tipo, metodo=metodo, **ids)

    obtenido = [None if pd.isna(v) else v for v in resultado["col"]]
    assert obtenido == esperado
    assert df["col"].tolist() == valores  # no modifica el original


@pytest.mark.parametrize(
    "valores, tipo, metodo, esperado",
    [
        (["False", "0"], "bool", "auto", [True, True]),  # todo texto no vacío es True
        (["-5"], "float", "forzar", [5.0]),  # pierde el signo de los enteros
        (["-5.9"], "int", "forzar", [5]),  # pierde signo y decimales
    ],
)
def test_corregir_tipo_datos_comportamientos_dudosos(ids, valores, tipo, metodo, esperado):
    """Ver hallazgos en docs/REFACTOR.md."""
    resultado = corregir_tipo_datos(pd.DataFrame({"col": valores}), "col", tipo, metodo=metodo, **ids)

    assert resultado["col"].tolist() == esperado


def test_corregir_tipo_no_soportado_lanza_y_audita(ids, auditoria):
    df = pd.DataFrame({"col": [1]})

    with pytest.raises(ValueError, match="no soportado"):
        corregir_tipo_datos(df, "col", "complejo", **ids)

    assert [r["accion"] for r in auditoria] == ["INICIO_TRANSFORMACION", "ERROR_TRANSFORMACION"]


@pytest.mark.parametrize(
    "funcion, args",
    [
        (corregir_tipo_datos, ("int",)),
        (estandarizar_fechas, ()),
        (convertir_unidades, ("g",)),
        (extraer_variables_fecha, ()),
    ],
)
def test_columna_inexistente_lanza(ids, funcion, args):
    with pytest.raises(ValueError, match="no existe"):
        funcion(pd.DataFrame({"col": [1]}), "otra", *args, **ids)


@pytest.mark.parametrize(
    "formato, esperado",
    [
        ("ISO", "2024-03-05"),
        ("DMY", "05/03/2024"),
        ("MDY", "03/05/2024"),
        ("YMD", "2024/03/05"),
        ("%Y%m%d", "20240305"),
    ],
)
def test_estandarizar_fechas_formatos(ids, formato, esperado):
    df = pd.DataFrame({"f": ["2024-03-05"]})

    resultado = estandarizar_fechas(df, "f", formato_destino=formato, **ids)

    assert resultado["f"].tolist() == [esperado]


def test_estandarizar_fechas_deja_nulo_lo_invalido(ids):
    df = pd.DataFrame({"f": ["2024-03-05", "2024-03-06", "2024-03-07", "nada"]})

    resultado = estandarizar_fechas(df, "f", formato_destino="datetime", **ids)

    assert resultado["f"].isna().tolist() == [False, False, False, True]


@pytest.mark.parametrize(
    "valores, origen, destino, esperado",
    [
        (["1500 mg", "250 mg"], None, "g", ["1.5 g", "0.25 g"]),
        ([2, 3], "kg", "g", ["2000.0 g", "3000.0 g"]),
        (["100 C"], "C", "F", ["212.0 F"]),
    ],
)
def test_convertir_unidades(ids, valores, origen, destino, esperado):
    df = pd.DataFrame({"v": valores})

    resultado = convertir_unidades(df, "v", destino, unidad_origen=origen, **ids)

    assert resultado["v"].tolist() == esperado


@pytest.mark.parametrize(
    "valores, mensaje",
    [([1, 2], "detectar la unidad"), (["1 kg"], "No hay factor")],
)
def test_convertir_unidades_sin_origen_o_sin_factor_lanza(ids, valores, mensaje):
    with pytest.raises(ValueError, match=mensaje):
        convertir_unidades(pd.DataFrame({"v": valores}), "v", "ml", **ids)


def test_extraer_todas_las_variables_de_fecha(ids):
    df = pd.DataFrame({"f": ["2024-03-09"]})  # sábado

    resultado = extraer_variables_fecha(df, "f", **ids)

    fila = resultado.iloc[0]
    assert (fila["f_anio"], fila["f_mes"], fila["f_dia"], fila["f_dia_semana"]) == (2024, 3, 9, 5)
    assert fila["f_nombre_dia"] == "Saturday"
    assert bool(fila["f_es_fin_de_semana"])
    assert resultado.shape[1] == 11


def test_extraer_solo_variables_pedidas_e_ignora_desconocidas(ids):
    df = pd.DataFrame({"f": ["2024-03-09"]})

    resultado = extraer_variables_fecha(df, "f", variables=["anio", "siglo"], **ids)

    assert resultado.columns.tolist() == ["f", "f_anio"]
