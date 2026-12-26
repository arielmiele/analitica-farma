"""Caracterización de src/datos/transformador.py."""
import pandas as pd
import pytest

from src.datos.transformador import (
    TIPO_POR_OPCION,
    corregir_tipo_datos,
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
        (["2024-03-05T10:30:00", " 2024-03-25T08:00:00 "], ["2024-03-05", "2024-03-25"]),
        (["05/03/2024 14:30", "25/03/2024 09:00"], ["2024-03-05", "2024-03-25"]),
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


def test_convertir_a_numero_deja_vacio_lo_que_no_lo_es(ids):
    df = pd.DataFrame({"col": ["1.5", "x"]})

    resultado = corregir_tipo_datos(df, "col", "float", **ids)

    assert [None if pd.isna(v) else v for v in resultado["col"]] == [1.5, None]
    assert df["col"].tolist() == ["1.5", "x"]  # no modifica el original


def test_corregir_tipo_no_soportado_lanza_y_audita(ids, auditoria):
    df = pd.DataFrame({"col": [1]})

    with pytest.raises(ValueError, match="no soportado"):
        corregir_tipo_datos(df, "col", "complejo", **ids)

    assert [r["accion"] for r in auditoria] == ["INICIO_TRANSFORMACION", "ERROR_TRANSFORMACION"]


@pytest.mark.parametrize(
    "funcion, args",
    [
        (corregir_tipo_datos, ("int",)),
        (extraer_variables_fecha, ()),
    ],
)
def test_columna_inexistente_lanza(ids, funcion, args):
    with pytest.raises(ValueError, match="no existe"):
        funcion(pd.DataFrame({"col": [1]}), "otra", *args, **ids)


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
