"""Analizar calidad: métricas una vez por dataset y solo la pestaña que se ve."""
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.datos import analizador
from src.ui import explicacion

PAGINA = str(Path(__file__).parent.parent / "pages" / "Datos" / "03_Analizar_Calidad.py")
PESTANAS = {
    ":material/table_view: Vista general": "Vista general",
    ":material/functions: Estadísticas": "Estadísticas descriptivas",
    ":material/search: Nulos y Duplicados": "Valores nulos y duplicados",
    ":material/bar_chart: Distribuciones": "Distribución de variables",
    ":material/target: vs Objetivo": "Comparativa con la variable objetivo",
}
BOTON = "Mostrar análisis comparativo y avanzado"
DF = pd.DataFrame({
    "ph": np.linspace(5, 7, 40), "temperatura": np.linspace(20, 30, 40),
    "linea": ["A", "B"] * 20, "estado": ["ok", "ok", "falla", "ok"] * 10,
})


def _pagina(df=DF):
    pagina = AppTest.from_file(PAGINA, default_timeout=60)
    for clave, valor in {"usuario_id": 7, "id_sesion": "s", "df": df, "filename": "x.csv",
                         "validacion_realizada": True, "validacion_completa": True}.items():
        pagina.session_state[clave] = valor
    return _correr(pagina)


def _correr(pagina):
    pagina.run()
    assert not pagina.exception and not pagina.error
    return pagina


def _ir_a(pagina, pestana):
    pagina.session_state["pestana_calidad"] = pestana
    return _correr(pagina)


def _graficos(pagina):
    return len(pagina.get("plotly_chart"))


def _elegir(pagina, clave, valor):
    pagina.multiselect(key=clave).select(valor)
    return _correr(pagina)


def _pedir_comparativo(pagina):
    next(b for b in pagina.button if b.label == BOTON).click()
    return _correr(pagina)


def test_las_metricas_se_calculan_una_vez_por_dataset(monkeypatch, auditoria):
    calculo = MagicMock(side_effect=analizador.generar_estadisticas_por_columna)
    monkeypatch.setattr(analizador, "generar_estadisticas_por_columna", calculo)

    pagina = _pagina()
    for pestana in PESTANAS:
        _ir_a(pagina, pestana)
    assert calculo.call_count == 1
    assert set(pagina.session_state["calidad_datos"]) == {
        "global", "evaluacion", "nulos_por_columna", "duplicados", "outliers", "estadisticas_columnas"
    }
    assert [r["accion"] for r in auditoria] == ["EDA_INICIO"]

    # Lo que hace estado.invalidar("datos") al cargar o corregir los datos
    del pagina.session_state["calidad_datos"]
    pagina.session_state["df"] = DF.head(10)
    _correr(pagina)
    assert calculo.call_count == 2
    assert pagina.session_state["calidad_datos"]["global"]["filas"] == 10


@pytest.mark.parametrize("columnas", [list(DF.columns), ["ph", "temperatura"], ["linea", "estado"]])
def test_cada_pestana_se_dibuja_sola(columnas):
    """Ninguna depende de algo definido en otra, haya o no columnas numéricas y categóricas."""
    for pestana, titulo in PESTANAS.items():
        pagina = AppTest.from_file(PAGINA, default_timeout=60)
        pagina.session_state["pestana_calidad"] = pestana
        for clave, valor in {"df": DF[columnas], "filename": "x.csv", "validacion_realizada": True,
                             "validacion_completa": True}.items():
            pagina.session_state[clave] = valor
        _correr(pagina)

        titulos = [h.value for h in pagina.header]
        assert [t for t in titulos if t in PESTANAS.values()] == [titulo]


def test_lo_elegido_y_el_comparativo_siguen_al_volver_a_la_pestana():
    pagina = _ir_a(_pagina(), ":material/bar_chart: Distribuciones")
    pagina.selectbox(key="distribucion_num").select("temperatura")
    _ir_a(pagina, ":material/target: vs Objetivo")
    pagina.selectbox(key="target_selector").select("estado")
    _correr(pagina)
    _elegir(pagina, "explicativas_num_selector", "ph")
    _elegir(pagina, "explicativas_cat_selector", "linea")
    assert _graficos(pagina) == 0
    _pedir_comparativo(pagina)
    assert _graficos(pagina) == 2

    _ir_a(pagina, ":material/bar_chart: Distribuciones")
    assert pagina.selectbox(key="distribucion_num").value == "temperatura"
    _ir_a(pagina, ":material/target: vs Objetivo")

    assert pagina.selectbox(key="target_selector").value == "estado"
    assert pagina.multiselect(key="explicativas_num_selector").value == ["ph"]
    assert _graficos(pagina) == 2


def test_al_cambiar_la_seleccion_hay_que_pedir_de_nuevo_el_comparativo():
    pagina = _ir_a(_pagina(), ":material/target: vs Objetivo")
    _elegir(pagina, "explicativas_num_selector", "temperatura")
    _pedir_comparativo(pagina)
    assert _graficos(pagina) == 1

    _elegir(pagina, "explicativas_cat_selector", "linea")
    assert _graficos(pagina) == 0


def test_con_otro_dataset_lo_elegido_antes_no_estorba():
    pagina = _ir_a(_pagina(), ":material/bar_chart: Distribuciones")
    pagina.selectbox(key="distribucion_num").select("temperatura")
    _ir_a(pagina, ":material/target: vs Objetivo")
    _elegir(pagina, "explicativas_num_selector", "temperatura")

    pagina.session_state["df"] = pd.DataFrame({"peso": [1.0, 2.0, 3.0], "turno": ["m", "t", "n"]})
    _correr(pagina)

    assert pagina.multiselect(key="explicativas_num_selector").value == []
    _ir_a(pagina, ":material/bar_chart: Distribuciones")
    assert pagina.selectbox(key="distribucion_num").value == "peso"


def test_explicar_dibuja_solo_la_clase_que_se_ve(monkeypatch):
    dibujadas = []
    monkeypatch.setattr(explicacion, "_resumen", lambda valores, *_: dibujadas.append(float(valores[0, 0])))
    valores = np.zeros((5, 2, 3)) + np.arange(3)  # cada clase, su número

    def vista(valores):
        import pandas as pd
        import shap

        from src.ui.explicacion import mostrar_grafico_importancias

        mostrar_grafico_importancias(
            pd.DataFrame({"feature": ["a", "b"], "importance": [1.0, 2.0]}),
            shap.Explanation(valores), ["c0", "c1", "c2"],
        )

    pagina = AppTest.from_function(vista, args=(valores,), default_timeout=60)
    _correr(pagina)
    pagina.session_state["pestana_clase_explicada"] = "c2"
    _correr(pagina)

    assert dibujadas == [0.0, 2.0]
    assert [t.label for t in pagina.tabs] == ["c0", "c1", "c2"]


def test_el_resumen_de_calidad_descarta_el_reporte_generado_sin_el():
    pagina = AppTest.from_file(PAGINA, default_timeout=60)
    for clave, valor in {"df": DF, "filename": "x.csv", "validacion_realizada": True,
                         "validacion_completa": True, "reporte_generado": True,
                         "resultado_reporte": {"pdf_bytes": b""}}.items():
        pagina.session_state[clave] = valor
    _correr(pagina)

    assert "reporte_generado" not in pagina.session_state
    assert "resultado_reporte" not in pagina.session_state

    # Un reporte generado después ya lo incluye: volver a la página no lo descarta
    pagina.session_state["reporte_generado"] = True
    _correr(pagina)
    assert pagina.session_state["reporte_generado"]
