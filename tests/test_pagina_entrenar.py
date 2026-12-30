"""Flujos de la página de entrenamiento, con el entrenamiento real reemplazado."""
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.database import modelos_db
from src.modelos import configurador, entrenador
from src.services import entrenamiento

PAGINA = str(Path(__file__).parent.parent / "pages" / "Machine Learning" / "05_Entrenar_Modelos.py")

DF = pd.DataFrame({
    "fecha": [f"2026-01-{i % 28 + 1:02d}" for i in range(40)],
    "peso": range(40),
    "rendimiento": [i * 1.5 for i in range(40)],
})


def _modelo(nombre, r2):
    return {
        "nombre": nombre, "tiempo_entrenamiento": 0.1,
        "metricas": {"r2": r2, "mse": 1.0, "rmse": 1.0, "mae": 0.5, "cv_score_media": r2, "cv_score_std": 0.1},
    }


RESULTADOS = {
    "tipo_problema": "regresion", "metrica_cv": "r2", "total_modelos": 2, "avisos": [],
    "modelos_exitosos": [_modelo("Ridge", 0.9), _modelo("SVR", 0.2)], "modelos_fallidos": [],
    "mejor_modelo": _modelo("Ridge", 0.9),
}


@pytest.fixture
def benchmarking(monkeypatch):
    falso = MagicMock(return_value=RESULTADOS)
    monkeypatch.setattr(entrenador, "ejecutar_benchmarking", falso)
    monkeypatch.setattr(entrenador, "obtener_ultimo_benchmarking", MagicMock(return_value=None))
    monkeypatch.setattr(configurador, "guardar_configuracion_modelo", MagicMock())
    return falso


def _guardado():
    return {
        **RESULTADOS, "variable_objetivo": "rendimiento", "predictoras_seleccionadas": ["peso", "fecha"],
        "huella_origen": entrenamiento.huella_de_origen(DF, ["fecha", "peso"], "rendimiento"),
    }


def _pagina(**estado):
    pagina = AppTest.from_file(PAGINA, default_timeout=60)
    base = {"usuario_id": 7, "id_sesion": "s", "df": DF, "variable_objetivo": "rendimiento",
            "variables_predictoras": ["fecha", "peso"], "tipo_problema": "regresion", "configuracion_confirmada": ("c",)}
    for clave, valor in {**base, **estado}.items():
        pagina.session_state[clave] = valor
    return pagina.run()


def _pulsar(pagina, texto):
    return next(b for b in pagina.button if texto in b.label).click().run()


def _ir_a(pagina, pestana, clave="pestana_entrenar_Mejor modelo_Tabla_Gráfico"):
    pagina.session_state[clave] = pestana
    pagina.run()
    assert not pagina.exception
    return pagina


def _acciones(auditoria):
    return [r["accion"] for r in auditoria if r["entidad"] == "Entrenar_Modelos"]


@pytest.mark.parametrize("opcion, columnas", [
    ("Convertir automáticamente", ["peso", "fecha_año", "fecha_mes", "fecha_dia"]),
    ("Eliminar columnas de fecha", ["peso"]),
    ("Mantener como están (podría causar errores)", ["fecha", "peso"]),
])
def test_las_fechas_se_tratan_como_se_eligio(benchmarking, auditoria, opcion, columnas):
    pagina = _pulsar(_pagina(), "Iniciar entrenamiento")
    benchmarking.assert_not_called()

    next(r for r in pagina.radio if "columnas de fecha" in r.label).set_value(opcion)
    pagina = _pulsar(pagina, "Confirmar y continuar")

    assert not pagina.exception
    assert list(benchmarking.call_args.args[0].columns) == columnas
    assert _acciones(auditoria) == ["INICIAR_BENCHMARKING", "BENCHMARKING_COMPLETADO"]


def test_volver_a_dibujar_no_reentrena_ni_audita(benchmarking, auditoria):
    pagina = _pagina(resultados_benchmarking=RESULTADOS)
    auditoria.clear()

    _ir_a(pagina, "Gráfico")
    _ir_a(pagina, "Tabla")

    assert not pagina.exception
    assert benchmarking.call_count == 0 and auditoria == []
    assert pagina.dataframe[0].value["Modelo"].tolist() == ["Ridge", "SVR"]


def test_un_entrenamiento_que_falla_se_audita_una_sola_vez(benchmarking, auditoria):
    benchmarking.side_effect = ValueError("sin datos")
    pagina = _pulsar(_pagina(variables_predictoras=["peso"]), "Iniciar entrenamiento")
    assert any("sin datos" in e.value for e in pagina.error)

    pagina.run()

    assert benchmarking.call_count == 1
    assert _acciones(auditoria) == ["INICIAR_BENCHMARKING", "ERROR_BENCHMARKING"]


def test_el_benchmarking_guarda_quien_entrena_y_con_que_archivo(benchmarking):
    _pulsar(_pagina(variables_predictoras=["peso"], filename="lotes.csv"), "Iniciar entrenamiento")

    recibido = benchmarking.call_args.kwargs
    assert (recibido["id_usuario"], recibido["nombre_dataset"]) == (7, "lotes.csv")


def test_el_aviso_de_que_no_se_guardo_sigue_al_redibujar(benchmarking):
    benchmarking.return_value = {**RESULTADOS, "avisos": ["El entrenamiento no se pudo guardar"]}
    pagina = _pulsar(_pagina(variables_predictoras=["peso"]), "Iniciar entrenamiento")

    pagina.run()

    assert any("no se pudo guardar" in a.value for a in pagina.warning)


def test_solo_se_recupera_el_benchmarking_propio(benchmarking):
    _pagina()

    entrenador.obtener_ultimo_benchmarking.assert_called_once_with(id_usuario=7)


def test_un_entrenamiento_guardado_de_otra_configuracion_no_cuenta_como_hecho(benchmarking):
    guardado = {**RESULTADOS, "variable_objetivo": "otra", "predictoras_seleccionadas": ["fecha", "peso"]}
    entrenador.obtener_ultimo_benchmarking.return_value = guardado

    pagina = _pagina()

    assert "resultados_benchmarking" not in pagina.session_state
    assert any("otra configuración" in c.value for c in pagina.caption)


def test_un_entrenamiento_guardado_de_la_misma_configuracion_se_muestra_como_anterior(benchmarking):
    entrenador.obtener_ultimo_benchmarking.return_value = _guardado()

    pagina = _pagina()

    assert pagina.session_state["resultados_benchmarking"]["variable_objetivo"] == "rendimiento"
    assert any("Entrenamiento anterior" in i.value for i in pagina.info)


@pytest.mark.parametrize("cambio", [{"peso": DF["peso"] + 1}, {"rendimiento": DF["rendimiento"] * 2}])
def test_un_entrenamiento_guardado_con_otros_datos_no_se_recupera(benchmarking, cambio):
    entrenador.obtener_ultimo_benchmarking.return_value = _guardado()

    pagina = _pagina(df=DF.assign(**cambio))

    assert "resultados_benchmarking" not in pagina.session_state
    assert any("otros datos" in c.value for c in pagina.caption)


def test_un_entrenamiento_guardado_sin_huella_no_se_puede_comprobar_y_no_se_recupera(benchmarking):
    guardado = _guardado()
    del guardado["huella_origen"]
    entrenador.obtener_ultimo_benchmarking.return_value = guardado

    assert "resultados_benchmarking" not in _pagina().session_state


def test_con_el_entrenamiento_anterior_vuelve_el_modelo_elegido(benchmarking, monkeypatch):
    entrenador.obtener_ultimo_benchmarking.return_value = {**_guardado(), "id": 4}
    consulta = MagicMock(return_value={"modelo": "SVR", "criterio": "elección del usuario"})
    monkeypatch.setattr(modelos_db, "obtener_ultima_seleccion", consulta)

    pagina = _pagina()

    assert not pagina.exception
    consulta.assert_called_once_with(4, 7)
    elegido = pagina.session_state["modelo_elegido"]
    assert elegido["modelo_recomendado"]["nombre"] == "SVR"
    assert elegido["criterio_usado"] == "elección del usuario"


def test_entrenar_guarda_la_huella_de_los_datos_sin_tratar_las_fechas(benchmarking):
    pagina = _pulsar(_pagina(), "Iniciar entrenamiento")
    _pulsar(pagina, "Confirmar y continuar")

    esperada = entrenamiento.huella_de_origen(DF, ["peso", "fecha"], "rendimiento")
    assert benchmarking.call_args.kwargs["huella_origen"] == esperada


def test_cada_metrica_del_ranking_arranca_con_su_orden_y_recuerda_el_elegido(benchmarking):
    pagina = _ir_a(_pagina(resultados_benchmarking=RESULTADOS), "Gráfico")
    metrica = next(s for s in pagina.selectbox if s.label == "Métrica a visualizar:")
    assert metrica.value == "cv_score_media"  # la que ordena la tabla
    assert pagina.segmented_control(key="ranking_orden_cv_score_media").value == "Descendente"

    metrica.select("rmse").run()
    assert pagina.segmented_control(key="ranking_orden_rmse").value == "Ascendente"

    pagina.segmented_control(key="ranking_orden_rmse").set_value("Descendente").run()
    assert not pagina.exception
    assert pagina.segmented_control(key="ranking_orden_rmse").value == "Descendente"


def test_los_modelos_con_error_tienen_su_pestana_y_el_resumen_los_cuenta(benchmarking):
    con_fallo = {**RESULTADOS, "total_modelos": 3, "modelos_fallidos": [{"nombre": "Lasso", "error": "no converge"}]}
    pagina = _pagina(resultados_benchmarking=con_fallo)
    assert [t.label for t in pagina.tabs] == ["Mejor modelo", "Tabla", "Gráfico", "Con errores"]
    assert any("3 modelos, 1 con errores" in c.value for c in pagina.caption)

    _ir_a(pagina, "Con errores", "pestana_entrenar_Mejor modelo_Tabla_Gráfico_Con errores")
    assert any("no converge" in w.value for w in pagina.warning)


def test_si_ningun_modelo_se_pudo_entrenar_solo_se_ven_los_errores(benchmarking):
    sin_exito = {**RESULTADOS, "total_modelos": 1, "modelos_exitosos": [], "mejor_modelo": None,
                 "modelos_fallidos": [{"nombre": "Lasso", "error": "no converge"}]}
    pagina = _pagina(resultados_benchmarking=sin_exito)

    assert not pagina.exception
    assert [t.label for t in pagina.tabs] == ["Con errores"]


def test_los_datos_se_dibujan_solo_al_abrir_el_desplegable(benchmarking):
    pagina = _pagina()
    assert not pagina.dataframe and not pagina.get("plotly_chart")

    pagina.session_state["ver_los_datos"] = True
    pagina.run()

    assert not pagina.exception
    assert len(pagina.dataframe) == 1 and len(pagina.get("plotly_chart")) == 1
