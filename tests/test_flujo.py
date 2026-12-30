"""
Los pasos del flujo: qué necesita cada uno, cuándo está hecho y cómo se ve en el menú.
"""
import tomllib
from importlib import import_module
from pathlib import Path
from unittest.mock import MagicMock
from types import SimpleNamespace

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.state import flujo

APP = str(Path(__file__).parent.parent / "app.py")


def _estado(**claves):
    base = dict(
        df=None, validacion_realizada=False, calidad_datos=None, configuracion_confirmada=None,
        resultados_benchmarking=None, pasos_vistos=frozenset(), modelo_final=None,
        interpretabilidad=None, reporte_generado=False, predicciones=None,
    )
    return SimpleNamespace(**{**base, **claves})


def test_sin_datos_solo_se_puede_cargar():
    e = _estado()

    assert flujo.faltante("cargar", e) is None
    assert flujo.faltante("validar", e).id == "cargar"
    assert flujo.primero_pendiente(e).id == "cargar"


def test_configurar_espera_a_validar_pero_no_a_analizar():
    e = _estado(df=pd.DataFrame({"a": [1]}))
    assert flujo.faltante("configurar", e).id == "validar"

    e.validacion_realizada = True
    assert flujo.faltante("configurar", e) is None
    assert not flujo.hecho("analizar", e)  # opcional: no frena
    assert flujo.primero_pendiente(e).id == "configurar"


def test_los_pasos_de_modelos_esperan_al_entrenamiento_y_el_reporte_al_modelo_elegido():
    e = _estado(df=pd.DataFrame({"a": [1]}), validacion_realizada=True, configuracion_confirmada=("t",))
    assert flujo.faltante("evaluar", e).id == "entrenar"
    assert flujo.faltante("recomendar", e).id == "entrenar"

    e.resultados_benchmarking = {"modelos_exitosos": []}
    assert flujo.faltante("evaluar", e) is None and flujo.faltante("validacion_cruzada", e) is None
    assert flujo.faltante("reporte", e).id == "recomendar"
    assert flujo.faltante("explicar", e).id == "recomendar"

    e.modelo_final = {"modelo_recomendado": {"nombre": "m"}}
    assert flujo.faltante("reporte", e) is None and flujo.faltante("explicar", e) is None


def test_evaluar_y_validacion_cruzada_cuentan_cuando_se_visitan():
    e = _estado()
    assert not flujo.hecho("evaluar", e)

    e.pasos_vistos = frozenset({"evaluar"})
    assert flujo.hecho("evaluar", e) and not flujo.hecho("validacion_cruzada", e)


def test_el_siguiente_salta_los_opcionales():
    assert flujo.siguiente("validar").id == "configurar"
    assert flujo.siguiente("entrenar").id == "recomendar"
    assert flujo.siguiente("evaluar").id == "recomendar"
    assert flujo.siguiente("reporte") is None


def test_contiguo_sigue_el_orden_y_la_numeracion_del_menu():
    assert flujo.contiguo("entrenar", +1).id == "evaluar"  # no saltea los opcionales
    assert flujo.contiguo("recomendar", -1).id == "validacion_cruzada"
    assert flujo.contiguo("cargar", -1) is None and flujo.contiguo("predecir", +1) is None


def test_con_todo_hecho_se_sigue_en_el_reporte():
    e = _estado(
        df=pd.DataFrame({"a": [1]}), validacion_realizada=True, configuracion_confirmada=("t",),
        resultados_benchmarking={"x": 1}, modelo_final={"m": 1}, reporte_generado=True,
    )

    assert flujo.primero_pendiente(e).id == "reporte"


def test_predecir_se_habilita_al_elegir_el_modelo_y_no_se_propone():
    e = _estado(resultados_benchmarking={"x": 1})
    assert flujo.faltante("predecir", e).id == "recomendar"

    e.modelo_final = {"m": 1}
    assert flujo.faltante("predecir", e) is None  # no espera al reporte
    assert flujo.siguiente("reporte") is None
    assert [p.id for p in flujo.PASOS[-2:]] == ["reporte", "predecir"]


def test_cada_paso_apunta_a_una_pagina_que_existe():
    raiz = Path(__file__).parent.parent
    assert all((raiz / p.pagina).is_file() for p in flujo.PASOS)
    assert all(p.requisito is None or p.requisito in {q.id for q in flujo.PASOS} for p in flujo.PASOS)


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("AUTH_ADMIN_PASSWORD", "Descartable-prueba-1")
    monkeypatch.setenv("DB_BACKEND", "sqlite")
    return AppTest.from_file(APP, default_timeout=60)


def _menu(app):
    """Los enlaces del menú: etiqueta -> (icono, deshabilitado)."""
    return {
        e.proto.label: (e.proto.icon, e.proto.disabled) for e in app.sidebar if e.type == "page_link"
    }


def _con_sesion(app, **claves):
    for clave, valor in {"logged_in": True, "usuario_nombre": "Ana", "usuario_rol": "admin",
                         "usuario_id": 1, **claves}.items():
        app.session_state[clave] = valor
    return app.run()


def test_sin_sesion_no_hay_menu(app):
    app.run()

    assert not app.exception
    assert not app.sidebar.button and not _menu(app)


def test_el_menu_bloquea_lo_que_falta_y_marca_el_paso_que_sigue(app):
    _con_sesion(app, df=pd.DataFrame({"a": [1, 2]}), filename="x.csv")

    assert not app.exception
    menu = _menu(app)
    assert menu["1. Cargar datos"] == (":material/check_circle:", False)
    assert menu["2. Validar datos"] == (":material/play_circle:", False)
    assert menu["4. Configurar datos"] == (":material/lock:", True)  # espera a validar
    assert menu["3. Analizar calidad (opcional)"][1] is True
    assert menu["10. Generar reporte"] == (":material/lock:", True)
    assert any("x.csv" in c.value for c in app.sidebar.caption)


def test_el_menu_se_actualiza_con_lo_que_hizo_la_pagina(app):
    _con_sesion(app, df=pd.DataFrame({"a": [1, 2]}), filename="x.csv", validacion_realizada=True)

    menu = _menu(app)
    assert menu["2. Validar datos"] == (":material/check_circle:", False)
    assert menu["4. Configurar datos"] == (":material/play_circle:", False)
    assert menu["5. Entrenar modelos"] == (":material/lock:", True)


def test_una_pagina_que_se_detiene_igual_deja_el_menu(app):
    _con_sesion(app, df=pd.DataFrame({"a": [1, 2]}), filename="x.csv")

    app.switch_page("pages/Machine Learning/09_Explicar_Modelo.py").run()

    assert not app.exception
    assert any("recomendar o elegir un modelo" in i.value for i in app.info)  # la página llamó a st.stop()
    assert "9. Explicar modelo (opcional)" in _menu(app)


def test_el_menu_se_redibuja_si_la_pagina_hizo_un_paso(app):
    _con_sesion(app, df=pd.DataFrame({"a": [1, 2]}), filename="x.csv")
    assert _menu(app)["2. Validar datos"][0] == ":material/play_circle:"

    app.switch_page("pages/Datos/02_Validar_Datos.py").run()

    assert not app.exception
    assert _menu(app)["2. Validar datos"][0] == ":material/check_circle:"  # la página validó durante esta corrida


def _botones(app):
    return {b.label: b for b in app.button}


def test_el_menu_ofrece_continuar_por_donde_corresponde(app):
    _con_sesion(app, df=pd.DataFrame({"a": [1, 2]}), filename="x.csv")

    continuar = next(b for b in app.sidebar.button if b.key == "continuar")
    assert continuar.label == "Continuar: 2. validar datos"


@pytest.mark.parametrize("predicciones", [None, {"filas": 1}])
def test_con_el_reporte_hecho_el_menu_no_propone_seguir(app, predicciones):
    _con_sesion(app, df=pd.DataFrame({"a": [1, 2]}), filename="x.csv", validacion_realizada=True,
                configuracion_confirmada=("c",), resultados_benchmarking={"x": 1}, reporte_generado=True,
                modelo_elegido={"modelo_recomendado": {"nombre": "Ridge"}}, predicciones=predicciones)

    assert not app.exception
    assert not any(b.key == "continuar" for b in app.sidebar.button)
    assert _menu(app)["11. Predecir con datos nuevos (opcional)"][1] is False


def test_sin_datos_el_menu_invita_a_empezar(app):
    _con_sesion(app)

    assert next(b for b in app.sidebar.button if b.key == "continuar").label == "Empezar: cargar datos"


def test_el_pie_de_la_pagina_sigue_la_numeracion_del_menu_y_deja_omitir_lo_opcional(app):
    _con_sesion(app, df=pd.DataFrame({"a": [1, 2]}), filename="x.csv", validacion_realizada=True,
                configuracion_confirmada=("c",), variable_objetivo="a", tipo_problema="regresion",
                resultados_benchmarking={
                    "modelos_exitosos": [], "modelos_fallidos": [], "tipo_problema": "regresion", "total_modelos": 0,
                    "mejor_modelo": None,
                })

    app.switch_page("pages/Machine Learning/05_Entrenar_Modelos.py").run()

    assert not app.exception
    botones = _botones(app)
    assert botones["← 4. Configurar datos"].disabled is False
    assert botones["6. Evaluar modelos (opcional) →"].disabled is False
    assert "Omitir lo opcional: ir a 8. Recomendar modelo →" in botones


def test_el_siguiente_espera_a_que_el_paso_este_hecho(app):
    _con_sesion(app, df=pd.DataFrame({"a": [1, 2]}), filename="x.csv", validacion_realizada=True,
                configuracion_confirmada=("c",), variable_objetivo="a", tipo_problema="regresion")

    app.switch_page("pages/Machine Learning/05_Entrenar_Modelos.py").run()

    botones = _botones(app)
    assert botones["6. Evaluar modelos (opcional) →"].disabled is True
    assert not any(b.startswith("Omitir") for b in botones)
    assert any("falta entrenar los modelos" in c.value for c in app.caption)


def test_la_base_se_prepara_una_vez_y_no_en_cada_redibujo(app, monkeypatch):
    # import_module: en src.database el nombre init_db es la función, no el módulo
    modulo = import_module("src.database.init_db")
    preparar = MagicMock(side_effect=modulo.init_db)
    monkeypatch.setattr(modulo, "init_db", preparar)

    app.run()
    app.run()

    assert not app.exception
    assert preparar.call_count == 1


def _cuenta(app):
    return app.sidebar.menu_button(key="cuenta")


@pytest.mark.parametrize(("rol", "opciones"), [
    ("admin", ["Mi cuenta", "Usuarios", "Cerrar sesión"]),
    ("usuario", ["Mi cuenta", "Cerrar sesión"]),
])
def test_la_cuenta_y_la_salida_van_en_el_desplegable_del_usuario(app, rol, opciones):
    _con_sesion(app, usuario_rol=rol)

    assert not app.exception
    assert _cuenta(app).label == f"Ana · {rol}"
    assert [o.split(": ", 1)[1] for o in _cuenta(app).options] == opciones


def test_elegir_en_el_desplegable_abre_la_pagina_o_cierra_la_sesion(app, monkeypatch):
    monkeypatch.setattr(import_module("src.state.session_manager").sesion.sesiones_db, "cerrar_sesion", MagicMock())
    _con_sesion(app)

    _cuenta(app).click("mi_cuenta").run()

    assert not app.exception
    assert any("Mi cuenta" in t.value for t in app.title)

    _cuenta(app).click("salir").run()

    assert not app.exception
    assert not app.sidebar.menu_button


def test_ajustar_el_menu_no_fija_la_app_en_un_solo_tema():
    """Un color o margen en [theme] o [theme.sidebar] quita la elección entre claro y oscuro."""
    config = tomllib.loads((Path(__file__).parent.parent / ".streamlit" / "config.toml").read_text(encoding="utf-8"))

    tema = config["theme"]
    assert set(tema) == {"light", "dark"}
    # Los colores cambian, pero ninguno puede faltar en uno de los dos
    assert set(tema["light"]) == set(tema["dark"])
    assert set(tema["light"]["sidebar"]) == set(tema["dark"]["sidebar"])
    assert tema["light"]["sidebar"]["paddingBottom"] == tema["dark"]["sidebar"]["paddingBottom"]
