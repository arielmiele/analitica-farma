"""Caracterización de src/datos/limpiador.py."""
import pandas as pd
import pytest

from src.datos.limpiador import detectar_duplicados, eliminar_duplicados, fusionar_duplicados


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
    assert [r["accion"] for r in auditoria] == ["duplicados_detectados"]


def test_detectar_duplicados_por_columnas(lotes, ids):
    info = detectar_duplicados(lotes, columnas=["lote"], **ids)

    assert info["cantidad"] == 2
    assert info["indices"] == [1, 3]


def test_detectar_sin_duplicados(ids, auditoria):
    info = detectar_duplicados(pd.DataFrame({"lote": ["A", "B"]}), **ids)

    assert info["cantidad"] == 0
    assert info["grupos_duplicados"].empty
    assert [r["accion"] for r in auditoria] == ["sin_duplicados"]


def test_detectar_con_columnas_inexistentes_devuelve_error(lotes, ids):
    info = detectar_duplicados(lotes, columnas=["no_existe"], **ids)

    assert "error" in info
    assert info["cantidad"] == 0


@pytest.mark.parametrize(
    "keep, indices_restantes",
    [("first", [0, 2, 4]), ("last", [1, 3, 4]), (False, [4])],
)
def test_eliminar_duplicados_segun_estrategia(lotes, ids, keep, indices_restantes):
    limpio, info = eliminar_duplicados(lotes, columnas=["lote"], keep=keep, **ids)

    assert limpio.index.tolist() == indices_restantes
    assert info["filas_eliminadas"] == 5 - len(indices_restantes)
    assert len(lotes) == 5  # no modifica el original


def test_eliminar_con_columnas_inexistentes_no_cambia_nada(lotes, ids):
    limpio, info = eliminar_duplicados(lotes, columnas=["no_existe"], **ids)

    assert "error" in info
    pd.testing.assert_frame_equal(limpio, lotes)


def test_fusionar_duplicados_toma_la_primera_fila_por_defecto(lotes, ids):
    fusionado, info = fusionar_duplicados(lotes, columnas=["lote"], **ids)

    assert fusionado["peso"].tolist() == [10.0, 20.0, 40.0]
    assert info["grupos_fusionados"] == 2  # en realidad cuenta filas eliminadas


def test_fusionar_duplicados_con_metodo_por_columna(lotes, ids):
    fusionado, _ = fusionar_duplicados(lotes, columnas=["lote"], metodo={"peso": "sum"}, **ids)

    assert fusionado["peso"].tolist() == [20.0, 50.0, 40.0]


def test_fusionar_sin_columnas_devuelve_error(lotes, ids):
    resultado, info = fusionar_duplicados(lotes, columnas=[], **ids)

    assert "error" in info
    pd.testing.assert_frame_equal(resultado, lotes)


def test_fusionar_descarta_filas_con_clave_nula(ids):
    """Comportamiento actual dudoso: ver hallazgos en docs/REFACTOR.md."""
    df = pd.DataFrame({"lote": ["A", None], "peso": [1.0, 2.0]})

    fusionado, info = fusionar_duplicados(df, columnas=["lote"], **ids)

    assert fusionado["lote"].tolist() == ["A"]
    assert info["filas_despues"] == 1
