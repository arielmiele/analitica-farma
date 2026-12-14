"""Cada fallo se avisa: nada de None, datos vacíos ni silencio."""
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from streamlit.testing.v1 import AppTest

from src.database import backend, datasets_db, modelos_db, sqlite_conn, supabase_conn
from src.database.init_db import _CREATE_TABLES
from src.datos import analizador, cargador, validador
from src.errores import ErrorDeOperacion
from src.modelos import entrenador, evaluador, modelo_serializer
from src.reportes import generador
from src.state import session_manager

PAGINAS = Path(__file__).parent.parent / "pages"
DATOS = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})


@pytest.fixture(autouse=True)
def base_temporal(monkeypatch, tmp_path):
    """SQLite vacío en una carpeta temporal; _DATASETS_DIR se calcula al importar y hay que moverlo."""
    monkeypatch.setattr(datasets_db, "_DATASETS_DIR", tmp_path / "datasets")
    monkeypatch.setattr(datasets_db, "get_backend", lambda: "sqlite")
    monkeypatch.setattr(modelos_db, "get_backend", lambda: "sqlite")
    conn = sqlite_conn.get_connection()
    conn.executescript(_CREATE_TABLES)
    conn.execute("INSERT INTO usuarios (id, nombre, email, hash_password, fecha_creacion) VALUES (7, 'u', 'u@x', 'h', 'f')")
    conn.commit()
    yield conn
    conn.close()


def _acciones(auditoria):
    return [r["accion"] for r in auditoria]


def _guardar(df):
    return datasets_db.guardar_dataset("d", "", 7, df, id_sesion="s", usuario="u")


# ── Datasets ─────────────────────────────────────────────────────────────────

def test_guardar_un_dataset_que_no_entra_en_parquet_lanza_y_no_deja_archivo():
    with pytest.raises(ErrorDeOperacion, match="No se pudo guardar"):
        _guardar(pd.DataFrame({"mezcla": [1, "a"]}))

    assert list(datasets_db._DATASETS_DIR.glob("*")) == []


def test_cargar_un_dataset_sin_archivo_dice_por_que():
    id_dataset = _guardar(DATOS)
    next(datasets_db._DATASETS_DIR.glob("*.parquet")).unlink()

    with pytest.raises(ErrorDeOperacion, match="No se encontró el archivo"):
        datasets_db.cargar_dataset_fisico(id_dataset)
    with pytest.raises(ErrorDeOperacion, match="no está registrado"):
        datasets_db.cargar_dataset_fisico("no-existe")


def test_eliminar_distingue_inexistente_de_fallido(base_temporal):
    assert datasets_db.eliminar_dataset("no-existe") is False

    base_temporal.execute("DROP TABLE datasets")
    with pytest.raises(ErrorDeOperacion, match="No se pudo eliminar"):
        datasets_db.eliminar_dataset("cualquiera")


@pytest.fixture
def supabase(monkeypatch):
    cliente, storage = MagicMock(), MagicMock()
    monkeypatch.setattr(datasets_db, "get_backend", lambda: "supabase")
    monkeypatch.setattr(supabase_conn, "get_client", lambda: cliente)
    monkeypatch.setattr(supabase_conn, "get_storage", lambda: storage)
    return cliente, storage.from_.return_value


def test_si_no_se_puede_borrar_el_archivo_en_supabase_se_conserva_el_registro(supabase):
    cliente, bucket = supabase
    bucket.remove.side_effect = OSError("storage caído")

    with pytest.raises(ErrorDeOperacion, match="storage caído"):
        datasets_db.eliminar_dataset("d1")

    cliente.table.return_value.delete.assert_not_called()


def test_si_falla_la_limpieza_en_supabase_se_informa_el_error_original(supabase, caplog):
    cliente, bucket = supabase
    cliente.table.return_value.insert.side_effect = OSError("sin conexión")
    bucket.remove.side_effect = OSError("tampoco")

    with pytest.raises(ErrorDeOperacion, match="sin conexión"):
        _guardar(DATOS)

    assert "Quedó sin borrar el archivo" in caplog.text


# ── Modelos ──────────────────────────────────────────────────────────────────

def test_serializar_y_deserializar_lanzan(ids, auditoria):
    with pytest.raises(ErrorDeOperacion, match="serializar"):
        modelo_serializer.serializar_modelo(lambda: None, **ids)
    with pytest.raises(ErrorDeOperacion, match="reconstruir"):
        modelo_serializer.deserializar_modelo("no es un modelo", **ids)

    assert _acciones(auditoria) == ["ERROR_SERIALIZAR_MODELO", "ERROR_DESERIALIZAR_MODELO"]


def test_un_modelo_que_falla_no_arrastra_a_los_demas(ids):
    modelos = [
        {"nombre": "bueno", "modelo_objeto": LinearRegression()},
        {"nombre": "malo", "modelo_objeto": lambda: None},
    ]
    guardado = modelo_serializer.serializar_modelos_benchmarking({"modelos_exitosos": modelos}, **ids)
    assert "error_serializacion" in guardado["modelos_exitosos"][1]
    assert "modelo_objeto" not in guardado["modelos_exitosos"][1]

    guardado["modelos_exitosos"][1].update(modelo_serializado="roto", tiene_modelo_objeto=True)
    cargado = modelo_serializer.deserializar_modelos_benchmarking(guardado, **ids)["modelos_exitosos"]

    assert isinstance(cargado[0]["modelo_objeto"], LinearRegression)
    assert "error_carga" in cargado[1]


def test_cargar_modelo_entrenado_lanza_si_falla_la_consulta(monkeypatch):
    monkeypatch.setattr(entrenador, "obtener_ultimo_benchmarking", MagicMock(side_effect=OSError("sin base")))

    with pytest.raises(ErrorDeOperacion, match="sin base"):
        entrenador.cargar_modelo_entrenado(listar=True)


def test_cargar_modelo_entrenado_dice_por_que_un_modelo_no_esta(monkeypatch):
    resultados = {"modelos_exitosos": [{"nombre": "m", "error_carga": "versión incompatible"}]}
    monkeypatch.setattr(entrenador, "obtener_ultimo_benchmarking", lambda **_: resultados)

    with pytest.raises(ErrorDeOperacion, match="versión incompatible"):
        entrenador.cargar_modelo_entrenado("m")


def test_un_fallo_del_historial_no_corta_el_guardado_pero_queda_auditado(monkeypatch, ids, auditoria):
    monkeypatch.setattr(entrenador, "insertar_historial_ejecucion", MagicMock(side_effect=OSError("disco")))

    id_benchmarking = entrenador.guardar_resultados_benchmarking(
        {"modelos_exitosos": [], "modelos_fallidos": []}, 7, ids["id_sesion"], ids["usuario"]
    )

    assert id_benchmarking == 1
    assert "ERROR_GUARDAR_HISTORIAL" in _acciones(auditoria)


# ── Evaluación y análisis ────────────────────────────────────────────────────

def test_los_benchmarkings_anteriores_se_leen_de_la_base_de_la_app(ids):
    entrenador.guardar_resultados_benchmarking(
        {"modelos_exitosos": [{"nombre": "m"}], "modelos_fallidos": [], "mejor_modelo": {"nombre": "m"}},
        7, ids["id_sesion"], ids["usuario"],
    )

    previos = evaluador.obtener_ultimos_benchmarkings(limite=5, id_usuario=7, **ids)

    assert [(p["mejor_modelo"], p["modelos_exitosos"]) for p in previos] == [("m", 1)]


def test_el_evaluador_lanza_en_lugar_de_devolver_vacio(base_temporal, ids):
    base_temporal.execute("DROP TABLE benchmarking_modelos")

    with pytest.raises(ErrorDeOperacion, match="benchmarkings"):
        evaluador.obtener_ultimos_benchmarkings(limite=5, id_usuario=7, **ids)
    with pytest.raises(ErrorDeOperacion, match="comparar"):
        evaluador.comparar_metricas_regresion({"m": {}}, None, None)


@pytest.mark.parametrize(
    "funcion",
    [
        "calcular_metricas_basicas",
        "analizar_nulos_por_columna",
        "detectar_outliers",
        "analizar_duplicados",
        "generar_estadisticas_por_columna",
        "evaluar_calidad_global",
    ],
)
def test_el_analizador_lanza_en_lugar_de_devolver_vacio(funcion):
    with pytest.raises(ErrorDeOperacion):
        getattr(analizador, funcion)(None, id_sesion="s")


def test_cargar_datos_de_entrada_sin_dataset_lanza():
    with pytest.raises(ErrorDeOperacion, match="datos de entrada"):
        cargador.cargar_datos_entrada()


# ── Excepciones deliberadas y secundarias ────────────────────────────────────

def test_un_texto_que_no_es_fecha_se_descarta_sin_error():
    assert validador.es_posible_fecha("lote-7") is False


def test_sin_secrets_toml_se_usan_las_variables_de_entorno(monkeypatch):
    sin_archivo = MagicMock()
    sin_archivo.get.side_effect = FileNotFoundError
    monkeypatch.setattr("streamlit.secrets", sin_archivo)
    monkeypatch.setenv("DB_BACKEND", "supabase")
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_KEY", raising=False)

    assert backend.get_backend() == "supabase"
    with pytest.raises(RuntimeError, match="Supabase no configurado"):
        supabase_conn.get_client.__wrapped__()


def test_salir_funciona_aunque_no_se_pueda_cerrar_la_sesion_en_la_base(monkeypatch, auditoria):
    class Estado(dict):
        __setattr__ = dict.__setitem__

    estado = Estado(id_sesion="s1", usuario_id=7, authenticated=True)
    monkeypatch.setattr(session_manager.st, "session_state", estado)
    monkeypatch.setattr(session_manager, "cerrar_sesion", MagicMock(side_effect=OSError("base bloqueada")))

    session_manager.SessionManager.logout()

    assert "authenticated" not in estado and estado["logged_in"] is False
    assert _acciones(auditoria) == ["ERROR_CERRAR_SESION"]


@pytest.mark.parametrize("grafico", ["_grafico_barras_modelos", "_grafico_shap"])
def test_un_grafico_que_falla_no_impide_el_reporte_y_queda_auditado(monkeypatch, auditoria, grafico):
    monkeypatch.setattr(generador, grafico, MagicMock(side_effect=ValueError("sin memoria")))
    monkeypatch.setattr(generador, "guardar_reporte", MagicMock())

    reporte = generador.generar_reporte_completo(
        calidad_datos={},
        benchmarking={"modelos_exitosos": [{"nombre": "m", "metricas": {"r2": 0.5}}], "tipo_problema": "regresion"},
        modelo_seleccionado={},
        interpretabilidad={"importancias": {"a": 1.0}, "shap_values": {"a": 1.0}},
        nombre_dataset="sintetico.csv",
        usuario="u",
    )

    assert reporte["pdf_bytes"].startswith(b"%PDF")
    assert "ERROR_GRAFICO_REPORTE" in _acciones(auditoria)


# ── Pantallas ────────────────────────────────────────────────────────────────

def _pagina(ruta, **estado):
    pagina = AppTest.from_file(str(PAGINAS / ruta), default_timeout=60)
    for clave, valor in {"usuario_id": 7, "id_sesion": "s", **estado}.items():
        pagina.session_state[clave] = valor
    return pagina.run()


def test_la_pagina_de_carga_muestra_por_que_no_se_cargo_el_dataset(monkeypatch, auditoria):
    id_dataset = _guardar(DATOS)
    next(datasets_db._DATASETS_DIR.glob("*.parquet")).unlink()

    pagina = _pagina("Datos/01_Cargar_Datos.py")
    pagina.selectbox[0].select("Seleccionar dataset guardado localmente").run()
    next(b for b in pagina.button if b.label == "Cargar dataset seleccionado").click().run()

    assert not pagina.exception
    assert any("No se encontró el archivo" in e.value for e in pagina.error)
    assert "ERROR_CARGA_LOCAL" in _acciones(auditoria)
    assert id_dataset


def test_la_pagina_de_calidad_avisa_y_no_guarda_un_resumen_a_medias(monkeypatch):
    monkeypatch.setattr(
        analizador, "detectar_outliers", MagicMock(side_effect=ErrorDeOperacion("No se pudieron detectar"))
    )

    pagina = _pagina(
        "Datos/03_Analizar_Calidad.py",
        df=DATOS, filename="sintetico.csv", validacion_completa=True, calidad_datos={"viejo": True},
    )

    assert not pagina.exception
    assert any("No se pudieron detectar" in e.value for e in pagina.error)
    assert pagina.session_state["calidad_datos"] is None
