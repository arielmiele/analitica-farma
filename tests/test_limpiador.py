"""Caracterización de src/datos/limpiador.py."""
import pandas as pd
import pytest

from src.datos.formateador import persistir_dataframe
from src.datos.limpiador import detectar_duplicados


@pytest.fixture
def lotes():
    return pd.DataFrame(
        {
            "lote": ["A", "A", "B", "B", "C"],
            "analista": ["ana", "ana", "luis", "eva", "eva"],
            "peso": [10.0, 10.0, 20.0, 30.0, 40.0],
        }
    )


def test_detectar_duplicados_en_todas_las_columnas(lotes, ids, auditoria):
    info = detectar_duplicados(lotes, **ids)

    assert info["cantidad"] == 1
    assert info["porcentaje"] == pytest.approx(20.0)
    assert info["indices"] == [1]
    assert info["grupos_duplicados"]["conteo"].tolist() == [2]
    assert [r["accion"] for r in auditoria] == ["DUPLICADOS_DETECTADOS"]


def test_detectar_duplicados_por_columnas(lotes, ids):
    info = detectar_duplicados(lotes, columnas=["lote"], **ids)

    assert info["cantidad"] == 2
    assert info["indices"] == [1, 3]


def test_detectar_sin_duplicados(ids, auditoria):
    info = detectar_duplicados(pd.DataFrame({"lote": ["A", "B"]}), **ids)

    assert info["cantidad"] == 0
    assert info["grupos_duplicados"].empty
    assert [r["accion"] for r in auditoria] == ["SIN_DUPLICADOS"]


def test_detectar_con_columnas_inexistentes_devuelve_error(lotes, ids):
    info = detectar_duplicados(lotes, columnas=["no_existe"], **ids)

    assert "error" in info
    assert info["cantidad"] == 0


@pytest.mark.parametrize("df, columnas", [
    (pd.DataFrame({"lote": ["A", "B"]}), None),
    (pd.DataFrame({"lote": ["A", "A"]}), None),
    (pd.DataFrame({"lote": ["A"]}), ["no_existe"]),
])
def test_la_auditoria_sin_un_objeto_afectado_lleva_na(df, columnas, ids, auditoria):
    detectar_duplicados(df, columnas=columnas, **ids)
    persistir_dataframe(df, {}, **ids)

    assert [r["id_entidad"] for r in auditoria] == ["N/A", "N/A"]
