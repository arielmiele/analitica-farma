"""
Estado de sesión: qué se reinicia al cambiar datos, configuración, modelos o usuario.
"""
import re
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.database import datasets_db
from src.modelos import configurador, entrenador
from src.state import estado as modulo_estado
from src.state import session_manager
from src.state.estado import estado

RAIZ = Path(__file__).parent.parent
PAGINAS = RAIZ / "pages"

DERIVADO = {
    "validacion_realizada": True,
    "calidad_datos": {"global": {}},
    "variable_objetivo": "y",
    "variables_predictoras": ["a"],
    "resultados_benchmarking": {"modelos_exitosos": []},
    "modelo_recomendado": {"modelo_recomendado": {}},
    "interpretabilidad": {"importancias": {}},
    "reporte_generado": True,
    "eventos_de_datos": {"evento"},  # lo ya auditado sobre estos datos
}


class _Sesion(dict):
    __setattr__ = dict.__setitem__


@pytest.fixture
def sesion(monkeypatch):
    sesion = _Sesion(DERIVADO, df=pd.DataFrame({"a": [1]}), usuario_id=7)
    monkeypatch.setattr(modulo_estado.st, "session_state", sesion)
    return sesion


@pytest.mark.parametrize(
    "desde, se_conservan",
    [
        ("datos", set()),
        ("configuracion", {"validacion_realizada", "calidad_datos", "variable_objetivo", "variables_predictoras",
                           "eventos_de_datos"}),
        ("entrenamiento", {"validacion_realizada", "calidad_datos", "variable_objetivo", "variables_predictoras",
                           "resultados_benchmarking", "eventos_de_datos"}),
    ],
)
def test_cada_nivel_borra_lo_suyo_y_conserva_lo_anterior(sesion, desde, se_conservan):
    estado.invalidar(desde)

    assert set(sesion) & set(DERIVADO) == se_conservan
    assert {"df", "usuario_id"} <= set(sesion)


def test_cargar_otro_dataset_descarta_todo_lo_derivado(sesion):
    nuevo = pd.DataFrame({"b": [2]})

    estado.cargar_dataset(nuevo, "otro.csv", "csv", None)

    assert not set(sesion) & set(DERIVADO)
    assert sesion["df"] is nuevo and estado.variables_predictoras == []
    assert estado.resultados_descartados


def test_confirmar_la_misma_configuracion_conserva_los_modelos(sesion):
    estado.tipo_problema = "regresion"
    estado.registrar_resultados(
        {"id": 1}, {"tipo_problema": "regresion", "variable_objetivo": "y", "variables_predictoras": ["a"]}
    )

    assert estado.confirmar_configuracion("regresion", "y", ["a"]) is False
    assert estado.resultados_benchmarking == {"id": 1}

    assert estado.confirmar_configuracion("regresion", "y", ["a", "b"]) is True
    assert estado.resultados_benchmarking is None
    assert estado.variables_predictoras == ["a", "b"]


def test_cerrar_sesion_no_deja_nada_para_el_siguiente_usuario(sesion, monkeypatch):
    monkeypatch.setattr(session_manager.sesion.sesiones_db, "cerrar_sesion", MagicMock())
    sesion["id_sesion"] = "s1"

    session_manager.SessionManager.logout()

    assert dict(sesion) == {"logged_in": False}


# ── Pantallas ────────────────────────────────────────────────────────────────

def _pagina(ruta, **claves):
    pagina = AppTest.from_file(str(PAGINAS / ruta), default_timeout=60)
    for clave, valor in {"usuario_id": 7, "id_sesion": "s", **claves}.items():
        pagina.session_state[clave] = valor
    pagina.run()
    assert not pagina.exception
    return pagina


def test_la_pagina_de_carga_solo_reinicia_al_cambiar_de_dataset(monkeypatch, auditoria):
    monkeypatch.setattr(datasets_db, "listar_datasets", lambda **_: [])
    pagina = _pagina("Datos/01_Cargar_Datos.py", df=pd.DataFrame({"a": [1]}), filename="x.csv", **DERIVADO)
    pagina.run()
    assert "modelo_recomendado" in pagina.session_state

    next(b for b in pagina.button if "dataset diferente" in b.label).click().run()
    next(b for b in pagina.button if b.label == "Reemplazar").click().run()  # hay trabajo: pregunta antes

    assert "modelo_recomendado" not in pagina.session_state
    assert "resultados_benchmarking" not in pagina.session_state


def test_entrenar_audita_al_usuario_y_no_se_repite_al_recargar(monkeypatch, auditoria):
    guardar = MagicMock()
    benchmarking = MagicMock(return_value={
        "tipo_problema": "regresion", "modelos_exitosos": [], "modelos_fallidos": [],
        "total_modelos": 0, "mejor_modelo": None,
    })
    monkeypatch.setattr(configurador, "guardar_configuracion_modelo", guardar)
    monkeypatch.setattr(entrenador, "ejecutar_benchmarking", benchmarking)
    df = pd.DataFrame({"a": range(40), "y": [i * 1.5 for i in range(40)]})
    pagina = _pagina(
        "Machine Learning/05_Entrenar_Modelos.py",
        df=df, variable_objetivo="y", variables_predictoras=["a"], tipo_problema="regresion",
        configuracion_confirmada=("c",), resultados_descartados=True,
    )

    next(b for b in pagina.button if "Iniciar entrenamiento" in b.label).click().run()
    pagina.session_state["modelo_recomendado"] = {"modelo_recomendado": {}}
    pagina.run()

    assert not pagina.exception
    assert guardar.call_count == 1 and guardar.call_args.kwargs["usuario"] == 7
    assert pagina.session_state["total_entrenamientos"] == 1
    assert "modelo_recomendado" in pagina.session_state


def test_no_se_recupera_de_la_base_lo_que_se_acaba_de_descartar(monkeypatch, auditoria):
    recuperar = MagicMock(return_value=None)
    monkeypatch.setattr(entrenador, "obtener_ultimo_benchmarking", recuperar)

    _pagina("Machine Learning/05_Entrenar_Modelos.py", df=pd.DataFrame({"a": [1, 2]}),
            configuracion_confirmada=("c",), variable_objetivo="a", tipo_problema="regresion",
            resultados_descartados=True)

    recuperar.assert_not_called()


def test_las_claves_de_negocio_no_vuelven_a_las_paginas():
    codigo = {f: f.read_text(encoding="utf-8") for f in [*PAGINAS.rglob("*.py"), RAIZ / "app.py"]}

    assert sum(texto.count("st.session_state") for texto in codigo.values()) <= 20
    for f in [*codigo, *(RAIZ / "src").rglob("*.py")]:
        assert not re.search(r"""["']predictores["']""", f.read_text(encoding="utf-8")), f


def test_los_resultados_guardados_se_descartan_con_lo_que_los_produjo(sesion):
    sesion.update(explicacion_vista={"modelo_id": "m"}, predicciones={"filas": 1},
                  validacion_cruzada={"m": {}}, pasos_vistos=frozenset({"evaluar"}))

    estado.invalidar("explicacion")
    # Otro criterio de elección no cambia la explicación ni las predicciones
    assert {"explicacion_vista", "predicciones"} <= set(sesion)

    estado.invalidar("modelo")
    assert not {"explicacion_vista", "predicciones"} & set(sesion) and "validacion_cruzada" in sesion

    estado.invalidar("entrenamiento")
    assert not {"validacion_cruzada", "pasos_vistos"} & set(sesion)


def test_marcar_visto_acumula_los_pasos(sesion):
    estado.marcar_visto("evaluar")
    estado.marcar_visto("validacion_cruzada")
    estado.marcar_visto("evaluar")

    assert estado.pasos_vistos == {"evaluar", "validacion_cruzada"}
