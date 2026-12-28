"""
Lo que se edita en Configurar no vale para el resto de la app hasta confirmarlo (PEN-14).
"""
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.datos import validador
from src.modelos import configurador
from src.state import estado as modulo_estado
from src.state.estado import _firma, estado

PAGINA = str(Path(__file__).parent.parent / "pages" / "Datos" / "04_Configurar_Datos.py")
DF = pd.DataFrame({"a": [float(i) for i in range(40)], "b": [float(i % 7) for i in range(40)],
                   "y": [float(i * 2) for i in range(40)]})
VIGENTE = {"tipo_problema": "regresion", "variable_objetivo": "y", "variables_predictoras": ["a", "b"],
           "configuracion_confirmada": _firma("regresion", "y", ["a", "b"])}


@pytest.fixture(autouse=True)
def guardar(monkeypatch):
    falso = MagicMock()
    monkeypatch.setattr(configurador, "guardar_configuracion_modelo", falso)
    return falso


def _abrir(claves):
    pagina = AppTest.from_file(PAGINA, default_timeout=60)
    for clave, valor in claves.items():
        pagina.session_state[clave] = valor
    pagina.run()
    assert not pagina.exception
    return pagina


def _confirmada(**claves):
    return _abrir({"usuario_id": 7, "id_sesion": "s", "df": DF, "filename": "x.csv",
                   "validacion_realizada": True, "paso_configuracion": 2,
                   "resultados_benchmarking": {"m": 1}, **VIGENTE, **claves})


def _pulsar(pagina, etiqueta):
    next(b for b in pagina.button if b.label == etiqueta).click().run()
    assert not pagina.exception
    return pagina


def _vigente(pagina):
    return {clave: pagina.session_state[clave] for clave in VIGENTE}


def _volver_a_entrar(pagina):
    """Salir y volver: se conserva el estado de negocio; los widgets de la página, no."""
    claves = ("usuario_id", "id_sesion", "df", "filename", "validacion_realizada", "paso_configuracion",
              "resultados_benchmarking", "borrador_tipo", "borrador_objetivo", "borrador_predictoras", *VIGENTE)
    return _abrir({c: pagina.session_state[c] for c in claves if c in pagina.session_state})


def _avisa(pagina):
    return any("sin confirmar" in w.value for w in pagina.warning)


def _cambiar_tipo(pagina):
    _pulsar(pagina, "Cambiar tipo de problema")


def _otro_tipo(pagina):
    _pulsar(pagina, "Cambiar tipo de problema")
    _pulsar(pagina, "Clasificación")


def _quitar_predictora(pagina):
    pagina.multiselect[0].set_value(["a"]).run()


def _vaciar_predictoras(pagina):
    pagina.multiselect[0].set_value([]).run()


def _otro_objetivo(pagina):
    pagina.selectbox[0].select("a").run()


EDICIONES = [_cambiar_tipo, _otro_tipo, _quitar_predictora, _vaciar_predictoras, _otro_objetivo]


@pytest.mark.parametrize("editar", EDICIONES)
def test_editar_sin_confirmar_no_cambia_la_configuracion_vigente(editar):
    pagina = _pulsar(_confirmada(), "Modificar configuración")
    assert not _avisa(pagina)  # todavía no se cambió nada

    editar(pagina)

    assert not pagina.exception
    assert _vigente(pagina) == VIGENTE
    assert pagina.session_state["resultados_benchmarking"] == {"m": 1}
    assert _avisa(pagina)


def test_el_borrador_sigue_al_volver_a_la_pagina():
    pagina = _pulsar(_confirmada(), "Modificar configuración")
    pagina.selectbox[0].select("a").run()
    pagina.multiselect[0].set_value(["b"]).run()

    pagina = _volver_a_entrar(pagina)

    assert pagina.selectbox[0].value == "a"
    assert pagina.multiselect[0].value == ["b"]
    assert _avisa(pagina)


def test_las_predictoras_vaciadas_siguen_vacias_al_volver():
    pagina = _pulsar(_confirmada(), "Modificar configuración")
    _vaciar_predictoras(pagina)

    assert _volver_a_entrar(pagina).multiselect[0].value == []


@pytest.mark.parametrize("editar", [_quitar_predictora, _cambiar_tipo])
def test_descartar_cambios_vuelve_al_resumen_sin_auditar(auditoria, editar):
    pagina = _pulsar(_confirmada(), "Modificar configuración")
    editar(pagina)
    antes = len(auditoria)

    _pulsar(pagina, "Descartar cambios")

    assert pagina.session_state["paso_configuracion"] == 2
    assert _vigente(pagina) == VIGENTE
    assert len(auditoria) == antes
    assert not _avisa(pagina)
    assert _pulsar(pagina, "Modificar configuración").multiselect[0].value == ["a", "b"]


def test_al_confirmar_el_borrador_pasa_a_ser_la_vigente(guardar):
    pagina = _pulsar(_confirmada(), "Modificar configuración")
    _quitar_predictora(pagina)

    _pulsar(pagina, "Confirmar selección")
    _pulsar(pagina, "Confirmar y descartar")

    assert pagina.session_state["variables_predictoras"] == ["a"]
    assert pagina.session_state["configuracion_confirmada"] == _firma("regresion", "y", ["a"])
    assert "resultados_benchmarking" not in pagina.session_state
    assert guardar.call_args.args[0]["variables_predictoras"] == ["a"]


def test_una_configuracion_invalida_no_se_escribe(monkeypatch, guardar):
    monkeypatch.setattr(validador, "validar_estructura", lambda *a, **k: (False, "no sirve"))
    pagina = _pulsar(_confirmada(resultados_benchmarking=None), "Modificar configuración")
    _quitar_predictora(pagina)

    _pulsar(pagina, "Confirmar selección")

    assert _vigente(pagina) == VIGENTE
    assert any("no sirve" in e.value for e in pagina.error)
    guardar.assert_not_called()


def test_un_dataset_nuevo_borra_el_borrador(monkeypatch):
    sesion = {"borrador_tipo": "regresion", "borrador_objetivo": "y", "borrador_predictoras": ["a"]}
    monkeypatch.setattr(modulo_estado.st, "session_state", sesion)

    estado.invalidar("datos")

    assert sesion == {}
