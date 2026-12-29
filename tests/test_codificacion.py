"""
La codificación que se guarda al entrenar (PEN-26): aplicada a un archivo tiene que dar lo mismo que
vio el modelo, venga como venga el archivo, y decir qué filas no se pueden interpretar.
"""
import io
import json

import numpy as np
import pandas as pd
import pytest

from src.database.formatos import a_json
from src.errores import ErrorDeOperacion
from src.modelos import codificacion, preprocesamiento
from src.modelos.preprocesamiento import FECHAS_CONVERTIR, FECHAS_ELIMINAR, FECHAS_MANTENER

FILAS = 90


def _csv(tabla):
    return tabla.to_csv(index=False)


def _leer(csv, **opciones):
    return pd.read_csv(io.StringIO(csv), **opciones)


def _datos():
    rng = np.random.default_rng(0)
    tabla = pd.DataFrame({
        "temperatura": rng.normal(20, 3, FILAS).round(2),
        "cuentas": rng.integers(0, 50, FILAS),
        "linea": rng.choice(["L1", "L2", "L3"], FILAS),
        "turno": rng.choice(["mañana", "noche", None], FILAS),
        "lote": rng.choice([f"C{i:02d}" for i in range(14)], FILAS),
        "proveedor": rng.choice([f"p{i:02d}" for i in range(13)] + [None], FILAS),
        "codigo": rng.choice([1, 2, 3], FILAS),
        "piloto": rng.choice([True, False], FILAS),
        "revisado": rng.choice([True, False, None], FILAS),
        "alta": pd.date_range("2024-01-01", periods=FILAS).strftime("%m/%d/%Y"),
        "vacia": [None] * FILAS,
    })
    tabla.loc[::7, "temperatura"] = np.nan
    tabla.loc[::11, "alta"] = None
    return tabla


def _entrenar(X, opcion, ids):
    """Lo que hacen el servicio y el entrenador antes de partir los datos, y lo que se guarda."""
    fechas = preprocesamiento.detectar_columnas_fecha(X)
    aprendida = codificacion.aprender(X, sin_usar=fechas if opcion == FECHAS_ELIMINAR else ())
    tratada, _ = preprocesamiento.tratar_fechas(X, fechas, opcion)
    matriz = preprocesamiento.preparar_datos_para_ml(tratada[sorted(tratada.columns)], **ids)
    return json.loads(json.dumps(a_json(aprendida))), matriz


def _aplicar(entrenado, csv):
    aprendida, matriz = entrenado
    return codificacion.aplicar(aprendida, matriz.columns.tolist(), matriz.to_numpy(float), _leer(csv, dtype=str))


@pytest.mark.parametrize("opcion", [FECHAS_CONVERTIR, FECHAS_ELIMINAR, FECHAS_MANTENER])
def test_los_datos_del_entrenamiento_dan_la_misma_matriz(ids, opcion):
    csv = _csv(_datos())
    X = _leer(csv)
    X["codigo"] = X["codigo"].astype("category")  # como la corrige «Validar datos»
    entrenado = _entrenar(X, opcion, ids)

    resultado = _aplicar(entrenado, csv)

    np.testing.assert_allclose(resultado.matriz, entrenado[1].to_numpy(float), rtol=1e-12)
    assert set(resultado.impedimentos) == {""}


@pytest.mark.parametrize("columna", ["lote", "turno", "proveedor", "revisado", "codigo"])
def test_una_columna_de_texto_pasada_a_categoria_tambien(ids, columna):
    csv = _csv(_datos()[[columna, "cuentas"]])
    X = _leer(csv)
    X[columna] = X[columna].astype("category")
    entrenado = _entrenar(X, FECHAS_CONVERTIR, ids)

    np.testing.assert_allclose(_aplicar(entrenado, csv).matriz, entrenado[1].to_numpy(float))


def test_cada_fila_sola_se_codifica_igual_que_en_el_archivo_completo(ids):
    csv = _csv(_datos())
    entrenado = _entrenar(_leer(csv), FECHAS_CONVERTIR, ids)
    completa = _aplicar(entrenado, csv).matriz
    encabezado, *filas = csv.splitlines()

    for i in range(0, FILAS, 9):
        sola = _aplicar(entrenado, f"{encabezado}\n{filas[i]}\n").matriz
        np.testing.assert_array_equal(sola[0], completa[i])


def test_el_orden_de_las_columnas_no_importa(ids):
    tabla = _datos()
    entrenado = _entrenar(_leer(_csv(tabla)), FECHAS_CONVERTIR, ids)

    np.testing.assert_array_equal(
        _aplicar(entrenado, _csv(tabla[tabla.columns[::-1]])).matriz, _aplicar(entrenado, _csv(tabla)).matriz
    )


def test_solo_se_exige_lo_que_llego_al_modelo(ids):
    aprendida, matriz = _entrenar(_leer(_csv(_datos())), FECHAS_ELIMINAR, ids)

    necesarias = {c["columna"] for c in codificacion.necesarias(aprendida, matriz.columns)}

    assert necesarias == set(_datos().columns) - {"vacia", "alta"}


ENTRENAMIENTO = (
    "temp,linea,piloto,alta\n10,L1,True,01/25/2024\n20,L2,False,02/03/2024\n30,L3,True,03/14/2024\n15,L1,False,01/02/2024\n"
)


@pytest.fixture
def chico(ids):
    return _entrenar(_leer(ENTRENAMIENTO), FECHAS_CONVERTIR, ids)


@pytest.mark.parametrize("fila, motivo", [
    ("15,L9,True,01/25/2024", "linea: «L9» no estaba al entrenar"),
    ("15,,True,01/25/2024", "linea: sin valor, y al entrenar no había vacíos"),
    ("tibio,L1,True,01/25/2024", "temp: «tibio» no es un número"),
    ('"15,5",L1,True,01/25/2024', "temp: «15,5» no es un número"),
    ("15,L1,quizas,01/25/2024", "piloto: «quizas» no es True ni False"),
    ("15,L1,,01/25/2024", "piloto: sin valor, y al entrenar no había vacíos"),
    ("15,L1,True,2024-01-25", "alta: «2024-01-25» no es una fecha con formato MM/DD/AAAA"),
])
def test_lo_que_no_se_puede_interpretar_impide_solo_esa_fila(chico, fila, motivo):
    resultado = _aplicar(chico, f"temp,linea,piloto,alta\n15,L2,False,01/25/2024\n{fila}\n")

    assert resultado.impedimentos.tolist() == ["", motivo]


@pytest.mark.parametrize("fila, nota", [
    ("45,L1,True,01/25/2024", "temp: 45 está fuera del rango de entrenamiento (10 a 30)"),
    (",L1,True,01/25/2024", "temp: sin valor, se usó la media del entrenamiento"),
    ("inf,L1,True,01/25/2024", "temp: sin valor, se usó la media del entrenamiento"),
    ("15,L1,True,", "alta: sin valor, se usó la media del entrenamiento"),
    ("15,L1,True,01/25/2026", "alta_año: 2026 está fuera del rango de entrenamiento (2024 a 2024)"),
    ("5,L1,TRUE,01/31/2024",
     "temp: 5 está fuera del rango de entrenamiento (10 a 30); "
     "alta_dia: 31 está fuera del rango de entrenamiento (2 a 25)"),
])
def test_lo_dudoso_se_marca_sin_impedir(chico, fila, nota):
    resultado = _aplicar(chico, f"temp,linea,piloto,alta\n{fila}\n")

    assert (resultado.impedimentos.tolist(), resultado.notas.tolist()) == ([""], [nota])


def test_la_fecha_se_lee_con_el_formato_del_entrenamiento(chico):
    # 03/05/2024 sola se leería como 3 de mayo; el entrenamiento es mes/día
    resultado = _aplicar(chico, "temp,linea,piloto,alta\n15,L1,True,03/05/2024\n")

    fila = dict(zip(chico[1].columns, resultado.matriz[0], strict=True))
    assert (fila["alta_mes"], fila["alta_dia"]) == (3, 5)
    assert resultado.avisos == []


def test_sin_formato_guardado_una_fecha_dudosa_se_avisa(ids):
    X = _leer(ENTRENAMIENTO)
    X["alta"] = pd.to_datetime(X["alta"])  # convertida en «Validar datos»: el formato no queda
    entrenado = _entrenar(X, FECHAS_CONVERTIR, ids)

    dudosa = _aplicar(entrenado, "temp,linea,piloto,alta\n15,L1,True,03/05/2024\n")
    clara = _aplicar(entrenado, "temp,linea,piloto,alta\n15,L1,True,2024-03-05\n")

    assert "se leyeron como DD/MM/AAAA" in dudosa.avisos[0]
    assert clara.avisos == [] and clara.impedimentos.tolist() == [""]


def test_con_otros_una_categoria_nueva_se_agrupa_y_se_marca_solo_si_es_nueva(ids):
    lotes = [f"C{i:02d}" for i in range(10) for _ in range(3)] + ["rara", "otra"]
    entrenado = _entrenar(pd.DataFrame({"lote": lotes}), FECHAS_CONVERTIR, ids)

    resultado = _aplicar(entrenado, "lote,x\nC05,1\nrara,1\nnunca,1\n,1\n")

    otros = entrenado[1].columns.get_loc("lote_OTROS")
    assert resultado.matriz[:3, otros].tolist() == [0, 1, 1]
    assert resultado.notas.tolist()[:3] == ["", "", "lote: «nunca» no estaba al entrenar, se agrupó en «OTROS»"]
    assert resultado.impedimentos.tolist() == ["", "", "", "lote: sin valor, y al entrenar no había vacíos"]


def test_un_codigo_numerico_se_reconoce_escrito_de_otra_forma(ids):
    X = pd.DataFrame({"codigo": pd.Series([1, 2, 3] * 5).astype("category")})
    entrenado = _entrenar(X, FECHAS_CONVERTIR, ids)

    resultado = _aplicar(entrenado, "codigo,x\n2,1\n02,1\n2.0,1\n7,1\n")

    assert resultado.matriz[:3, entrenado[1].columns.get_loc("codigo_2")].tolist() == [1, 1, 1]
    assert resultado.impedimentos.tolist() == ["", "", "", "codigo: «7» no estaba al entrenar"]


def test_dos_variables_con_el_mismo_nombre_final_no_se_adivinan(ids):
    entrenado = _entrenar(pd.DataFrame({"a": ["x", "b", "x"], "a_x": [1, 2, 3]}), FECHAS_CONVERTIR, ids)

    with pytest.raises(ErrorDeOperacion, match="mismo nombre"):
        _aplicar(entrenado, "a,a_x\nx,1\n")
