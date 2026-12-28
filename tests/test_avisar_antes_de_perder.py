"""
Avisar antes de perder trabajo (ST-6, etapa E): cargar otro dataset o confirmar otra configuración
pregunta solo si hay algo hecho que se descartaría.
"""
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.database import datasets_db
from src.modelos import configurador
from src.state import flujo
from src.state.estado import estado

PAGINAS = Path(__file__).parent.parent / "pages"
CARGAR = "Datos/01_Cargar_Datos.py"
CONFIGURAR = "Datos/04_Configurar_Datos.py"
DF = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0] * 5, "b": [4.0, 3.0, 2.0, 1.0] * 5, "y": [0, 1] * 10})
ENTRENADO = {"resultados_benchmarking": {"modelos_exitosos": [{"nombre": "m"}]}}


class _Sesion(dict):
    """Lo mínimo del estado que usa flujo.hecho: lo que no se pasó, vale None."""
    __getattr__ = dict.get

    def __init__(self, **claves):
        super().__init__({"pasos_vistos": frozenset(), **claves})


@pytest.fixture(autouse=True)
def sin_base(monkeypatch):
    monkeypatch.setattr(datasets_db, "listar_datasets", lambda **_: [])
    monkeypatch.setattr(configurador, "guardar_configuracion_modelo", MagicMock())


def _pagina(ruta, **claves):
    pagina = AppTest.from_file(str(PAGINAS / ruta), default_timeout=60)
    for clave, valor in {"usuario_id": 7, "id_sesion": "s", **claves}.items():
        pagina.session_state[clave] = valor
    pagina.run()
    assert not pagina.exception
    return pagina


def _boton(pagina, etiqueta):
    return next(b for b in pagina.button if etiqueta in b.label)


# --- Qué se perdería ---------------------------------------------------------------------------

def test_sin_trabajo_hecho_no_hay_nada_que_descartar():
    assert flujo.trabajo_hecho_desde("cargar", e=_Sesion(df=DF)) == []


def test_el_trabajo_hecho_sale_en_el_orden_del_menu():
    e = _Sesion(df=DF, validacion_realizada=True, configuracion_confirmada=("c",), pasos_vistos=frozenset({"evaluar"}), **ENTRENADO)

    despues_de_cargar = [p.id for p in flujo.trabajo_hecho_desde("cargar", e=e)]
    despues_de_configurar = [p.id for p in flujo.trabajo_hecho_desde("configurar", e=e)]

    assert despues_de_cargar == ["validar", "configurar", "entrenar", "evaluar"]
    assert despues_de_configurar == ["entrenar", "evaluar"]  # evaluar solo cuenta si se recorrió


# --- Detectar el cambio sin ejecutarlo -----------------------------------------------------------

def test_cambia_la_configuracion_no_modifica_nada(monkeypatch):
    sesion = {"configuracion_confirmada": None, "resultados_benchmarking": {"m": 1}}
    from src.state import estado as modulo
    monkeypatch.setattr(modulo.st, "session_state", sesion)

    assert estado.cambia_la_configuracion("regresion", "y", ["a"]) is True
    assert sesion == {"configuracion_confirmada": None, "resultados_benchmarking": {"m": 1}}  # solo mira

    estado.confirmar_configuracion("regresion", "y", ["a"])
    assert estado.cambia_la_configuracion("regresion", "y", ["a"]) is False
    assert estado.cambia_la_configuracion("regresion", "y", ["a", "b"]) is True


# --- Cargar otro dataset -------------------------------------------------------------------------

def test_cambiar_de_dataset_sin_trabajo_hecho_no_pregunta():
    pagina = _pagina(CARGAR, df=DF, filename="x.csv")

    _boton(pagina, "dataset diferente").click().run()

    assert not any(b.label == "Reemplazar" for b in pagina.button)
    assert pagina.session_state["df"] is None


def test_cambiar_de_dataset_con_trabajo_hecho_dice_que_se_pierde():
    pagina = _pagina(CARGAR, df=DF, filename="x.csv", validacion_realizada=True, **ENTRENADO)

    _boton(pagina, "dataset diferente").click().run()

    texto = " ".join(m.value for m in pagina.markdown)
    assert "validar datos, entrenar modelos" in texto
    assert pagina.session_state["df"] is DF  # todavía no se tocó nada


def test_cancelar_deja_todo_como_estaba():
    pagina = _pagina(CARGAR, df=DF, filename="x.csv", validacion_realizada=True, **ENTRENADO)
    _boton(pagina, "dataset diferente").click().run()

    _boton(pagina, "Cancelar").click().run()

    assert pagina.session_state["df"] is DF
    assert pagina.session_state["resultados_benchmarking"] == ENTRENADO["resultados_benchmarking"]


def test_confirmar_descarta_el_trabajo_y_el_dataset():
    pagina = _pagina(CARGAR, df=DF, filename="x.csv", validacion_realizada=True, **ENTRENADO)
    _boton(pagina, "dataset diferente").click().run()

    _boton(pagina, "Reemplazar").click().run()

    assert pagina.session_state["df"] is None
    assert "resultados_benchmarking" not in pagina.session_state
    assert "validacion_realizada" not in pagina.session_state


# --- Confirmar otra configuración ----------------------------------------------------------------

CONFIGURACION = {
    "df": DF, "filename": "x.csv", "validacion_realizada": True, "tipo_problema": "clasificacion",
    "variable_objetivo": "y", "paso_configuracion": 1,
    "borrador_tipo": "clasificacion", "borrador_objetivo": "y", "borrador_predictoras": ["a", "b"],
}


def _configurar(predictoras_confirmadas, **claves):
    from src.state.estado import _firma
    return _pagina(
        CONFIGURAR, **CONFIGURACION, variables_predictoras=["a", "b"],
        configuracion_confirmada=_firma("clasificacion", "y", predictoras_confirmadas), **claves,
    )


def test_confirmar_la_misma_configuracion_no_pregunta():
    pagina = _configurar(["a", "b"], **ENTRENADO)

    _boton(pagina, "Confirmar selección").click().run()

    assert not any(b.label == "Confirmar y descartar" for b in pagina.button)
    assert pagina.session_state["paso_configuracion"] == 2
    assert "resultados_benchmarking" in pagina.session_state


def test_otra_configuracion_sin_entrenamientos_no_pregunta():
    pagina = _configurar(["a"])

    _boton(pagina, "Confirmar selección").click().run()

    assert pagina.session_state["paso_configuracion"] == 2


def test_otra_configuracion_con_modelos_pregunta_y_cancelar_no_cambia_nada(auditoria):
    pagina = _configurar(["a"], **ENTRENADO)

    _boton(pagina, "Confirmar selección").click().run()
    assert "entrenar modelos" in " ".join(m.value for m in pagina.markdown)
    _boton(pagina, "Cancelar").click().run()

    assert pagina.session_state["paso_configuracion"] == 1
    assert "resultados_benchmarking" in pagina.session_state
    assert "INVALIDAR_BENCHMARKING" not in [r["accion"] for r in auditoria]


def test_otra_configuracion_confirmada_descarta_y_audita_una_vez(auditoria):
    pagina = _configurar(["a"], **ENTRENADO)
    _boton(pagina, "Confirmar selección").click().run()

    _boton(pagina, "Confirmar y descartar").click().run()

    assert pagina.session_state["paso_configuracion"] == 2
    assert "resultados_benchmarking" not in pagina.session_state
    assert [r["accion"] for r in auditoria].count("INVALIDAR_BENCHMARKING") == 1


# --- Modificar los datos en Validar (PEN-7) ------------------------------------------------------

VALIDAR = "Datos/02_Validar_Datos.py"
CODIGOS = pd.DataFrame({"codigo": [1, 2, 3] * 40})  # entero con pocos valores: ofrece «categórica»
FECHAS = pd.DataFrame({"fecha": ["2024-01-01", "2024-01-01", "2024-02-01", "2024-02-01"] * 3})

# (datos, botón que pide la acción, botón del diálogo, evento que audita la acción)
CAMBIOS_DE_DATOS = [
    pytest.param(CODIGOS, "Aplicar correcciones", "confirmar_aplicar_correcciones", "CORRECCION_TIPO", id="correcciones"),
    pytest.param(FECHAS, "Extraer variables", "confirmar_extraer_variables", "EXTRACCION_FECHA_UI", id="extraccion"),
]


def _pedir_cambio(df, boton, **claves):
    pagina = _pagina(VALIDAR, df=df.copy(), filename="x.csv", **claves)
    _boton(pagina, boton).click().run()
    assert not pagina.exception
    return pagina


def _claves(pagina):
    return [b.key for b in pagina.button]


@pytest.mark.parametrize("df, boton, confirmar, evento", CAMBIOS_DE_DATOS)
def test_modificar_los_datos_sin_trabajo_hecho_no_pregunta(auditoria, df, boton, confirmar, evento):
    pagina = _pedir_cambio(df, boton)

    assert confirmar not in _claves(pagina)
    assert [r["accion"] for r in auditoria].count(evento) == 1


@pytest.mark.parametrize("df, boton, confirmar, evento", CAMBIOS_DE_DATOS)
def test_modificar_los_datos_dice_que_se_pierde_y_cancelar_no_cambia_nada(auditoria, df, boton, confirmar, evento):
    pagina = _pedir_cambio(df, boton, **ENTRENADO)

    assert "descarta lo que se hizo después: entrenar modelos" in " ".join(m.value for m in pagina.markdown)
    pagina.button(key=confirmar.replace("confirmar_", "cancelar_")).click().run()

    pd.testing.assert_frame_equal(pagina.session_state["df"], df)
    assert "resultados_benchmarking" in pagina.session_state
    assert confirmar not in _claves(pagina)
    assert evento not in [r["accion"] for r in auditoria]


@pytest.mark.parametrize("df, boton, confirmar, evento", CAMBIOS_DE_DATOS)
def test_al_confirmar_se_modifican_los_datos_y_se_descarta_una_vez(auditoria, df, boton, confirmar, evento):
    pagina = _pedir_cambio(df, boton, **ENTRENADO)

    pagina.button(key=confirmar).click().run()

    assert not pagina.exception
    assert not pagina.session_state["df"].dtypes.equals(df.dtypes)  # otro tipo u otras columnas
    assert "resultados_benchmarking" not in pagina.session_state
    assert [r["accion"] for r in auditoria].count(evento) == 1


@pytest.mark.parametrize("trabajo, avisa", [({}, False), (ENTRENADO, True)])
def test_eliminar_duplicados_dice_tambien_que_trabajo_se_pierde(trabajo, avisa):
    pagina = _pedir_cambio(CODIGOS, "Eliminar duplicados", **trabajo)

    texto = " ".join(m.value for m in pagina.markdown)
    assert "filas** repetidas" in texto
    assert ("Además, eliminar duplicados descarta lo que se hizo después: entrenar modelos" in texto) is avisa
