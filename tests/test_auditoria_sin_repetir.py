"""
Redibujar una página no repite filas en la auditoría, y los mensajes anteriores a un
st.rerun() se siguen viendo.
"""
import ast
from pathlib import Path

import bcrypt
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.database import datasets_db, usuarios_db
from src.modelos import configurador, entrenador
from src.state.estado import _firma

RAIZ = Path(__file__).parent.parent
PAGINAS = RAIZ / "pages"
DF = pd.DataFrame({"nivel": [1.5, 2.5, 3.5] * 20, "lote": ["a", "b"] * 30})


def _pagina(ruta, **claves):
    pagina = AppTest.from_file(str(PAGINAS / ruta), default_timeout=60)
    for clave, valor in {"usuario_id": 7, "id_sesion": "s", **claves}.items():
        pagina.session_state[clave] = valor
    pagina.run()
    assert not pagina.exception
    return pagina


def _redibujar(pagina, veces=2):
    for _ in range(veces):
        pagina.run()
        assert not pagina.exception
    return pagina


def _acciones(auditoria):
    return [r["accion"] for r in auditoria]


def test_validar_datos_registra_el_resultado_una_vez(auditoria):
    _redibujar(_pagina("Datos/02_Validar_Datos.py", df=DF, filename="x.csv"))

    acciones = _acciones(auditoria)
    assert acciones.count("INICIO_VALIDACION") == 1
    assert sum(a in ("VALIDACION_EXITOSA", "VALIDACION_ERRORES") for a in acciones) == 1


def test_analizar_calidad_registra_el_inicio_una_vez_por_dataset(auditoria):
    pagina = _redibujar(_pagina("Datos/03_Analizar_Calidad.py", df=DF, filename="x.csv", validacion_realizada=True))

    assert _acciones(auditoria).count("EDA_INICIO") == 1
    assert sum(a in ("VALIDACION_EXITOSA", "VALIDACION_ERRORES") for a in _acciones(auditoria)) == 1

    pagina.session_state["filename"] = "otro.csv"
    _redibujar(pagina)

    assert _acciones(auditoria).count("EDA_INICIO") == 2


def test_analizar_calidad_sin_datos_avisa_y_no_muestra_el_analisis(auditoria):
    pagina = _redibujar(_pagina("Datos/03_Analizar_Calidad.py"))

    assert any("Primero hay que validar los datos" in i.value for i in pagina.info)
    assert not _acciones(auditoria)


def test_el_aviso_de_problemas_de_la_validacion_automatica_se_ve(auditoria):
    df = pd.DataFrame({"codigo": [1, 2, 3] * 40})

    pagina = _pagina("Datos/03_Analizar_Calidad.py", df=df, filename="x.csv", validacion_realizada=True)

    assert any("de tipo" in w.value for w in pagina.warning)


def test_validacion_cruzada_solo_registra_el_analisis_al_pedirlo(monkeypatch, auditoria):
    modelo = {"nombre": "m", "modelo_objeto": object()}
    resultados = {"modelos_exitosos": [modelo], "tipo_problema": "regresion", "variable_objetivo": "y"}
    monkeypatch.setattr(entrenador, "obtener_ultimo_benchmarking", lambda **_: None)
    pagina = _pagina("Machine Learning/07_Validacion_Cruzada.py", resultados_benchmarking=resultados)
    auditoria.clear()

    _redibujar(pagina)

    assert "ACCESO_PAGINA" not in _acciones(auditoria)
    assert "INICIO_ANALISIS_VALIDACION_CRUZADA" not in _acciones(auditoria)


def test_el_mensaje_de_dataset_cargado_sigue_visible(monkeypatch, auditoria):
    monkeypatch.setattr(datasets_db, "listar_datasets",
                        lambda **_: [{"nombre": "uno", "id_dataset": "abcdefgh123", "descripcion": ""}])
    monkeypatch.setattr(datasets_db, "cargar_dataset_fisico", lambda _: DF)
    pagina = _pagina("Datos/01_Cargar_Datos.py")
    pagina.session_state["pestana_carga"] = ":material/folder_open: Dataset guardado"
    pagina.run()

    next(b for b in pagina.button if b.label == "Cargar dataset seleccionado").click().run()

    assert not pagina.exception
    assert any("cargado" in s.value for s in pagina.success)


@pytest.fixture
def login(monkeypatch):
    clave = bcrypt.hashpw(b"correcta", bcrypt.gensalt(4)).decode()
    monkeypatch.setattr(usuarios_db, "cargar_credentials_para_auth", lambda: {
        "usernames": {"a@b.com": {"name": "A", "email": "a@b.com", "password": clave}}
    })
    pagina = AppTest.from_file(str(PAGINAS / "00_Logueo.py"), default_timeout=60)
    pagina.secrets["auth"] = {"cookie_key": "clave-de-prueba-de-la-cookie-con-largo-suficiente"}
    pagina.run()
    assert not pagina.exception
    return pagina


def _intentar(pagina, usuario, clave):
    pagina.text_input[0].input(usuario)
    pagina.text_input[1].input(clave)
    pagina.button[0].click().run()
    assert not pagina.exception


def test_login_registra_una_fila_por_intento_fallido(login, auditoria):
    _redibujar(login)
    assert _acciones(auditoria) == ["LOGIN_PENDIENTE"]

    _intentar(login, "a@b.com", "mala")
    assert any("incorrectos" in e.value for e in login.error)
    _redibujar(login)
    assert _acciones(auditoria).count("LOGIN_FALLIDO") == 1

    _intentar(login, "a@b.com", "mala")
    assert _acciones(auditoria).count("LOGIN_FALLIDO") == 2
    assert _acciones(auditoria).count("LOGIN_PENDIENTE") == 1


def test_ninguna_funcion_con_cache_audita():
    """Con caché, repetir la llamada no auditaría y devolvería lo de otra sesión."""
    con_problema = []
    for archivo in [RAIZ / "app.py", *PAGINAS.rglob("*.py"), *(RAIZ / "src").rglob("*.py")]:
        for nodo in ast.walk(ast.parse(archivo.read_text(encoding="utf-8"))):
            if not isinstance(nodo, ast.FunctionDef):
                continue
            con_cache = any("cache_data" in ast.unparse(d) for d in nodo.decorator_list)
            if con_cache and "log_audit" in ast.unparse(nodo):
                con_problema.append(f"{archivo.name}:{nodo.name}")
    assert con_problema == []


@pytest.mark.parametrize("boton, borrados", [("cancelar", []), ("confirmar", ["abcdefgh123"])])
def test_un_dataset_guardado_solo_se_borra_al_confirmar(monkeypatch, auditoria, boton, borrados):
    eliminados = []
    monkeypatch.setattr(datasets_db, "listar_datasets",
                        lambda **_: [{"nombre": "uno", "id_dataset": "abcdefgh123", "descripcion": ""}])
    monkeypatch.setattr(datasets_db, "eliminar_dataset", lambda i: eliminados.append(i) or True)
    pagina = _pagina("Datos/01_Cargar_Datos.py", df=DF, filename="x.csv")

    pagina.button(key="eliminar_abcdefgh123").click().run()
    assert eliminados == []

    pagina.button(key=f"{boton}_eliminar_abcdefgh123").click().run()

    assert not pagina.exception
    assert eliminados == borrados
    assert _acciones(auditoria).count("ELIMINAR_DATASET") == len(borrados)


def test_cada_carga_de_un_csv_se_audita_y_muestra_sus_avisos(monkeypatch, auditoria):
    monkeypatch.setattr(datasets_db, "listar_datasets", lambda **_: [])
    pagina = _pagina("Datos/01_Cargar_Datos.py")
    # Una columna vacía genera una advertencia de validación
    pagina.file_uploader[0].upload("x.csv", b"a,b\n1,\n2,\n3,\n", "text/csv").run()

    for _ in range(2):
        next(b for b in pagina.button if b.label == "Cargar Datos").click().run()
        assert not pagina.exception

    assert _acciones(auditoria).count("CARGA_DATOS") == 2
    assert any("cargado exitosamente" in s.value for s in pagina.success)
    assert len(pagina.warning) > 0


def test_validacion_cruzada_se_calcula_una_vez_y_se_dibuja_desde_el_estado(monkeypatch, auditoria):
    from src.ui.validacion_cruzada import analisis, visualizacion

    llamadas = {"calculo": 0, "dibujo": 0}

    def calcular(*_, **__):
        llamadas["calculo"] += 1
        return {"modelo": "m"}

    def dibujar(*_):
        llamadas["dibujo"] += 1

    monkeypatch.setattr(analisis, "generar_analisis_completo_validacion_cruzada", calcular)
    monkeypatch.setattr(visualizacion, "mostrar_resultados_analisis", dibujar)
    modelo = {"nombre": "m", "modelo_objeto": object()}
    resultados = {
        "modelos_exitosos": [modelo], "tipo_problema": "regresion", "variable_objetivo": "y",
        "total_filas": 10, "X_test": [1], "y_test": [1],
    }
    pagina = _pagina("Machine Learning/07_Validacion_Cruzada.py", resultados_benchmarking=resultados)
    assert llamadas == {"calculo": 0, "dibujo": 0}

    next(b for b in pagina.button if "Ejecutar" in b.label).click().run()
    _redibujar(pagina)

    assert not pagina.exception
    assert llamadas == {"calculo": 1, "dibujo": 3}
    assert _acciones(auditoria).count("DATOS_VALIDACION_OK") == 1
    assert "validacion_cruzada" in pagina.session_state and "m" in pagina.session_state["validacion_cruzada"]


def test_explicar_modelo_dibuja_la_explicacion_guardada_sin_recalcular(monkeypatch, auditoria):
    from src.ui import explicar_modelo

    dibujos = []
    monkeypatch.setattr(explicar_modelo, "mostrar_grafico_importancias", lambda *a: dibujos.append(a))
    vista = {"modelo_id": "m", "importancias": "tabla", "shap_values": "valores", "clases": None,
             "minoritaria": 0, "alcance": "", "avisos": ["aviso guardado"]}
    df = DF.assign(y=[0.0, 1.0, 2.0] * 20)

    pagina = _pagina(
        "Machine Learning/09_Explicar_Modelo.py", df=df, variable_objetivo="y",
        modelo_recomendado={"modelo_recomendado": {"nombre": "m"}}, explicacion_vista=vista,
        resultados_benchmarking={"modelos_exitosos": [{"nombre": "m"}, {"nombre": "otro"}]},
    )
    _redibujar(pagina)

    assert len(dibujos) == 3
    assert any("aviso guardado" in w.value for w in pagina.warning)
    assert "EXPLICACION_SHAP" not in _acciones(auditoria)

    # Con otro modelo elegido, la explicación guardada no corresponde y no se muestra
    pagina.session_state["modelo_recomendado"] = {"modelo_recomendado": {"nombre": "otro"}}
    pagina.run()
    assert len(dibujos) == 3


# El objetivo tiene 10 % de nulos: se puede usar, pero deja una advertencia en la auditoría
CON_NULOS = pd.DataFrame({
    "a": [float(i) for i in range(40)],
    "y": [None if i < 4 else float(i) for i in range(40)],
    "z": [None if i < 2 else float(i % 9) for i in range(40)],
    "listas": [[i % 2] for i in range(40)],
})
ADVERTENCIA = "ADVERTENCIA_VARIABLE_OBJETIVO_NULOS"


def _elegir_variables(monkeypatch, **claves):
    monkeypatch.setattr(configurador, "guardar_configuracion_modelo", lambda *a, **k: None)
    return _pagina("Datos/04_Configurar_Datos.py", **{
        "df": CON_NULOS, "filename": "x.csv", "validacion_realizada": True, "paso_configuracion": 1,
        "borrador_tipo": "regresion", "borrador_objetivo": "y", **claves,
    })


def _pulsar(pagina, etiqueta):
    next(b for b in pagina.button if b.label == etiqueta).click().run()
    assert not pagina.exception


@pytest.mark.parametrize("con_dialogo", [False, True])
def test_configurar_avisa_de_los_nulos_una_sola_vez(monkeypatch, auditoria, con_dialogo):
    entrenado = {
        "tipo_problema": "regresion", "variable_objetivo": "y", "variables_predictoras": ["a"],
        "configuracion_confirmada": _firma("regresion", "y", ["a"]), "resultados_benchmarking": {"m": 1},
    }
    pagina = _redibujar(_elegir_variables(monkeypatch, **(entrenado if con_dialogo else {})))

    _pulsar(pagina, "Confirmar selección")
    if con_dialogo:
        _pulsar(pagina, "Confirmar y descartar")

    assert pagina.session_state["paso_configuracion"] == 2
    assert _acciones(auditoria).count(ADVERTENCIA) == 1


def test_cada_objetivo_con_nulos_deja_su_advertencia(monkeypatch, auditoria):
    pagina = _elegir_variables(monkeypatch)

    for objetivo in ("z", "y", "z"):
        pagina.selectbox[0].select(objetivo).run()
        assert not pagina.exception

    assert [r["id_entidad"] for r in auditoria if r["accion"] == ADVERTENCIA] == ["y", "z"]


def test_con_datos_nuevos_la_advertencia_vuelve_a_registrarse(monkeypatch, auditoria):
    pagina = _elegir_variables(monkeypatch)
    # Lo que hace estado.invalidar("datos") al cargar o corregir los datos
    del pagina.session_state["eventos_de_datos"]

    _redibujar(pagina)

    assert _acciones(auditoria).count(ADVERTENCIA) == 2


def test_un_error_al_validar_el_objetivo_se_registra_una_vez(monkeypatch, auditoria):
    # Contar las clases de una columna de listas lanza TypeError
    _redibujar(_elegir_variables(monkeypatch, borrador_tipo="clasificacion", borrador_objetivo="listas"))

    assert _acciones(auditoria).count("ERROR_VALIDAR_VARIABLE_OBJETIVO") == 1


def _lugar_de_los_desplegables(pagina):
    return {nodo.label: indice for indice, nodo in pagina.main.children.items() if nodo.type == "expander"}


@pytest.mark.parametrize("seccion", ["carga", "datasets"])
def test_los_desplegables_de_carga_no_se_mueven_cuando_se_van_los_avisos(monkeypatch, auditoria, seccion):
    # Si cambian de lugar, el navegador los trata como nuevos, los cierra y esconde lo que dicen adentro
    monkeypatch.setattr(datasets_db, "listar_datasets", lambda **k: [])
    pagina = AppTest.from_file(str(PAGINAS / "Datos/01_Cargar_Datos.py"), default_timeout=60)
    for clave, valor in {"usuario_id": 7, "id_sesion": "s", "df": DF, "filename": "x.csv",
                         f"avisos_{seccion}": [("success", "Listo."), ("info", "Otro.")]}.items():
        pagina.session_state[clave] = valor
    pagina.run()
    con_avisos = _lugar_de_los_desplegables(pagina)

    pagina.run()

    assert not pagina.success
    assert con_avisos and _lugar_de_los_desplegables(pagina) == con_avisos


def test_un_dataset_guardado_se_abre_con_su_nombre_sin_el_id(monkeypatch, auditoria):
    monkeypatch.setattr(datasets_db, "listar_datasets",
                        lambda **_: [{"nombre": "lotes.csv", "id_dataset": "abcdefgh123", "descripcion": ""}])
    monkeypatch.setattr(datasets_db, "cargar_dataset_fisico", lambda _: DF)
    pagina = _pagina("Datos/01_Cargar_Datos.py")
    pagina.session_state["pestana_carga"] = ":material/folder_open: Dataset guardado"
    pagina.run()

    next(b for b in pagina.button if b.label == "Cargar dataset seleccionado").click().run()

    assert pagina.session_state["filename"] == "lotes.csv"
