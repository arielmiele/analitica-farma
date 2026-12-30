"""
Pruebas de la página 02 ejecutándola con AppTest de Streamlit.

La auditoría sigue reemplazada por la fixture de conftest porque la página corre en el mismo proceso.
"""
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.datos import transformador

PAGINA = str(Path(__file__).parent.parent / "pages" / "Datos" / "02_Validar_Datos.py")


def _abrir(df):
    pagina = AppTest.from_file(PAGINA, default_timeout=60)
    pagina.session_state["df"] = df
    pagina.session_state["filename"] = "sintetico.csv"
    pagina.session_state["usuario_id"] = 7
    pagina.session_state["id_sesion"] = "sesion-123"
    pagina.run()
    assert not pagina.exception
    return pagina


def _aplicar(pagina, opcion):
    pagina.selectbox(key="tipo_0_opcion").select(opcion)
    next(b for b in pagina.button if "Aplicar correcciones" in b.label).click()
    pagina.run()
    assert not pagina.exception
    return pagina.session_state["df"]


def _acciones(auditoria):
    return [r["accion"] for r in auditoria]


CASOS = {
    "codigo": pd.DataFrame({"codigo": [1, 2, 3] * 40}),
    "texto_numerico": pd.DataFrame({"peso": ["1.5", "2.5", "3.5"]}),
    "texto_fecha": pd.DataFrame({"alta": ["05/03/2024", "25/03/2024", "07/04/2024"]}),
}


@pytest.mark.parametrize(
    "caso, opcion, es_del_tipo",
    [
        ("codigo", "Convertir a categórica", lambda s: isinstance(s.dtype, pd.CategoricalDtype)),
        ("texto_numerico", "Convertir a numérico", pd.api.types.is_float_dtype),
        ("texto_fecha", "Convertir a fecha", pd.api.types.is_datetime64_any_dtype),
    ],
)
def test_cada_conversion_de_la_pantalla_se_aplica(auditoria, caso, opcion, es_del_tipo):
    df = CASOS[caso]

    resultado = _aplicar(_abrir(df.copy()), opcion)

    assert es_del_tipo(resultado.iloc[:, 0])
    assert "CORRECCION_TIPO" in _acciones(auditoria)
    assert "ERROR_CORRECCION" not in _acciones(auditoria)


@pytest.mark.parametrize(
    "caso, opcion",
    [
        ("codigo", "Mantener como numérica"),
        ("texto_numerico", "Mantener como texto"),
        ("texto_fecha", "Mantener como texto"),
    ],
)
def test_mantener_no_modifica_ni_audita_una_correccion(auditoria, caso, opcion):
    df = CASOS[caso]

    resultado = _aplicar(_abrir(df.copy()), opcion)

    pd.testing.assert_frame_equal(resultado, df)
    assert not {"CORRECCION_TIPO", "ERROR_CORRECCION", "PERSISTIR_DATAFRAME"} & set(_acciones(auditoria))


def test_las_notas_y_sugerencias_de_fecha_no_cuentan_como_problemas(auditoria):
    # Ambigua y con valores repetidos: lleva la nota de formato y la sugerencia de extraer variables
    pagina = _abrir(pd.DataFrame({"alta": pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01"] * 4)}))

    assert not pagina.error
    # El resumen solo cuenta las filas repetidas
    assert [w.value.split(". ")[0] for w in pagina.warning] == ["Para revisar: 9 filas duplicadas (75.0 %)"]
    assert any("se recomienda extraer" in i.value for i in pagina.info)
    assert any("Extraer variables" in b.label for b in pagina.button)


def test_la_deteccion_de_duplicados_audita_la_sesion_correcta(auditoria):
    _abrir(pd.DataFrame({"lote": ["a", "a", "b"]}))

    registro = next(r for r in auditoria if r["accion"] == "DUPLICADOS_DETECTADOS")

    assert registro["id_sesion"] == "sesion-123"


def test_se_extraen_solo_las_variables_de_fecha_elegidas(auditoria):
    fechas = ["2024-01-01", "2024-01-01", "2024-02-01", "2024-02-01", "2024-03-01"] * 2
    pagina = _abrir(pd.DataFrame({"fecha": fechas}))

    pagina.multiselect[0].set_value(["anio", "mes"])
    next(b for b in pagina.button if "Extraer" in b.label).click()
    pagina.run()

    assert pagina.session_state["df"].columns.tolist() == ["fecha", "fecha_anio", "fecha_mes"]
    registro = next(r for r in auditoria if r["accion"] == "EXTRACCION_FECHA")
    assert registro["id_sesion"] == "sesion-123"


def _mensajes(elementos):
    return " | ".join(e.value for e in elementos)


def test_el_aviso_de_correccion_sigue_visible_tras_redibujar(auditoria):
    pagina = _abrir(CASOS["codigo"].copy())

    _aplicar(pagina, "Convertir a categórica")

    assert "Se aplicaron 1 correcciones" in _mensajes(pagina.success)


def test_un_error_de_correccion_no_se_pierde_si_otra_columna_se_corrige(auditoria, monkeypatch):
    def falla(_):
        raise ValueError("no se pudo")

    monkeypatch.setattr(transformador, "_a_fecha", falla)
    df = pd.DataFrame({"codigo": [1, 2, 3] * 40, "alta": ["25/03/2024", "26/03/2024", "07/04/2024"] * 40})
    pagina = _abrir(df)
    for selector in pagina.selectbox:
        for opcion in ("Convertir a categórica", "Convertir a fecha"):
            if opcion in selector.options:
                selector.select(opcion)

    next(b for b in pagina.button if "Aplicar correcciones" in b.label).click()
    pagina.run()

    assert "Se aplicaron 1 correcciones" in _mensajes(pagina.success)
    assert "columna alta" in _mensajes(pagina.error)


def _pedir_borrado_de_duplicados():
    pagina = _abrir(pd.DataFrame({"lote": ["a", "a", "a", "b"]}))
    next(b for b in pagina.button if b.label == "Eliminar duplicados").click()
    pagina.run()
    return pagina


def test_eliminar_duplicados_pide_confirmacion(auditoria):
    pagina = _pedir_borrado_de_duplicados()

    assert len(pagina.session_state["df"]) == 4
    assert any("**2 filas**" in m.value for m in pagina.markdown)

    pagina.button(key="cancelar_eliminar_duplicados").click().run()

    assert len(pagina.session_state["df"]) == 4
    assert "ELIMINACION_DUPLICADOS" not in _acciones(auditoria)
    assert "cancelar_eliminar_duplicados" not in [b.key for b in pagina.button]


def test_al_confirmar_se_eliminan_los_duplicados_y_se_informa_cuantos(auditoria):
    pagina = _pedir_borrado_de_duplicados()

    pagina.button(key="confirmar_eliminar_duplicados").click().run()

    assert not pagina.exception
    assert len(pagina.session_state["df"]) == 2
    assert _acciones(auditoria).count("ELIMINACION_DUPLICADOS") == 1
    assert "Se eliminaron 2 filas duplicadas. Quedan 2." in _mensajes(pagina.success)


def test_al_extraer_variables_se_informan_las_columnas_creadas(auditoria):
    fechas = ["2024-01-01", "2024-01-01", "2024-02-01", "2024-02-01", "2024-03-01"] * 2
    pagina = _abrir(pd.DataFrame({"fecha": fechas}))
    pagina.multiselect[0].set_value(["anio", "mes"])

    next(b for b in pagina.button if "Extraer" in b.label).click()
    pagina.run()

    assert "Columnas extraídas: fecha_anio, fecha_mes" in _mensajes(pagina.success)
    pagina.run()
    assert "Columnas extraídas" not in _mensajes(pagina.success)


def test_la_tabla_de_duplicados_incluye_las_filas_con_nulos(auditoria):
    pagina = _abrir(pd.DataFrame({"a": [1, 1, 2, 2], "b": [None, None, 3.0, 3.0]}))

    tabla = next(d.value for d in pagina.dataframe if "Veces" in d.value.columns)
    assert sorted(tabla["a"]) == [1, 2] and list(tabla["Veces"]) == [2, 2]
