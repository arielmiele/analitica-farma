"""
Predecir con datos nuevos (PEN-26): del archivo subido al resultado, su auditoría y la página 11.
"""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from streamlit.testing.v1 import AppTest

from src.database.formatos import a_json
from src.errores import ErrorDeOperacion
from src.modelos import codificacion, entrenador
from src.modelos.modelo_serializer import deserializar_modelos_benchmarking
from src.services import entrenamiento, prediccion

PAGINA = str(Path(__file__).parent.parent / "pages" / "Prediccion" / "11_Predecir.py")
SUMA_POR_LINEA = {"L1": 0, "L2": 50, "L3": 100}


class _Archivo(io.BytesIO):
    """Como el de st.file_uploader: un BytesIO con nombre."""

    def __init__(self, texto, nombre="nuevos.csv", codificacion="utf-8"):
        super().__init__(texto.encode(codificacion))
        self.name = nombre


@pytest.fixture
def entrenar(monkeypatch, ids):
    """Entrena un catálogo corto y devuelve el benchmarking como vuelve de la base."""
    filas = []
    monkeypatch.setattr(entrenador, "REGRESSION_MODELS", {"Lineal": LinearRegression()})
    monkeypatch.setattr(entrenador, "CLASSIFICATION_MODELS",
                        {"Logistica": LogisticRegression(), "Vecinos": KNeighborsClassifier()})
    monkeypatch.setattr(entrenador, "insertar_benchmarking_modelos",
                        lambda resultados, *_: filas.append(json.loads(json.dumps(a_json(resultados)))) or 7)
    monkeypatch.setattr(entrenador, "insertar_historial_ejecucion", lambda **_: 1)
    monkeypatch.setattr(entrenamiento.configurador, "guardar_configuracion_modelo", lambda *_, **__: 1)

    def _entrenar(objetivo="rendimiento"):
        rng = np.random.default_rng(0)
        df = pd.DataFrame({"temp": rng.normal(20, 3, 120).round(1), "linea": rng.choice(list(SUMA_POR_LINEA), 120)})
        df["rendimiento"] = df["temp"] + df["linea"].map(SUMA_POR_LINEA)
        df["estado"] = np.where(df["rendimiento"] > 70, "revisión", "aprobado")
        df["conforme"] = (df["rendimiento"] > 70).astype(int)
        tipo = "regresion" if objetivo == "rendimiento" else "clasificacion"
        plan = entrenamiento.plan_de_entrenamiento(df, ["temp", "linea"], objetivo, tipo, 0.2, "f1_macro")
        entrenamiento.entrenar(df, plan, 1, **ids)
        return deserializar_modelos_benchmarking({**filas[-1], "id": 7}, **ids)

    return _entrenar


def _predecir(benchmarking, csv, ids, modelo="Lineal", **archivo):
    return prediccion.predecir(_Archivo(csv, **archivo), benchmarking, modelo, **ids)


def _de_prediccion(auditoria):
    return [r for r in auditoria if r["entidad"] == "Predecir"]


def test_una_sola_fila_se_predice_con_la_categoria_correcta(entrenar, ids):
    """El caso que daba 20 en lugar de 120: con una sola línea en el archivo, L3 pasaba por L1."""
    resultado = _predecir(entrenar(), "temp,linea\n20,L3\n", ids)

    assert resultado["tabla"]["prediccion"].tolist() == pytest.approx([120])
    assert resultado["columnas"] == {"prediccion": "prediccion", "observaciones": "observaciones"}


def test_cada_fila_conserva_su_lugar_y_su_motivo(entrenar, ids):
    csv = "id,temp,linea\n001,20,L1\n002,20,L9\n003,90,L2\n004,20,L3\n"

    resultado = _predecir(entrenar(), csv, ids)

    tabla = resultado["tabla"]
    assert tabla["id"].tolist() == ["001", "002", "003", "004"]  # como venía, no 1, 2, 3
    assert tabla["prediccion"].tolist() == pytest.approx([20, np.nan, 140, 120], nan_ok=True)
    assert tabla["observaciones"][0] == "" == tabla["observaciones"][3]
    assert tabla["observaciones"][1] == "Sin predicción. linea: «L9» no estaba al entrenar"
    assert "temp: 90 está fuera del rango" in tabla["observaciones"][2]
    assert (resultado["filas"], resultado["predichas"], resultado["marcadas"]) == (4, 3, 1)
    assert resultado["avisos"] == ["Columnas del archivo que el modelo no usa: id."]


@pytest.mark.parametrize("modelo", ["Logistica", "Vecinos"])
def test_en_clasificacion_da_la_clase_original_y_su_probabilidad(entrenar, ids, modelo):
    tabla = _predecir(entrenar("estado"), "temp,linea\n20,L3\n20,L9\n20,L1\n", ids, modelo)["tabla"]

    assert tabla["prediccion"].tolist() == ["revisión", None, "aprobado"]
    assert tabla["probabilidad"].isna().tolist() == [False, True, False]
    assert (tabla["probabilidad"].dropna() > 0.5).all()


def test_con_clases_numericas_da_el_numero(entrenar, ids):
    tabla = _predecir(entrenar("conforme"), "temp,linea\n20,L3\n20,L1\n", ids, "Logistica")["tabla"]

    assert tabla["prediccion"].tolist() == ["1", "0"]


@pytest.mark.parametrize("objetivo, modelo", [("rendimiento", "Lineal"), ("estado", "Logistica")])
def test_un_archivo_sin_ninguna_fila_util_no_falla(entrenar, ids, objetivo, modelo):
    resultado = _predecir(entrenar(objetivo), "temp,linea\nx,L1\n20,L9\n", ids, modelo)

    assert resultado["predichas"] == 0 and resultado["tabla"]["prediccion"].isna().all()


def test_volver_a_subir_un_resultado_no_pisa_sus_columnas(entrenar, ids):
    benchmarking = entrenar()
    primero = _predecir(benchmarking, "temp,linea\n20,L3\n", ids)
    csv = prediccion.a_csv(primero["tabla"]).decode("utf-8-sig")

    segundo = _predecir(benchmarking, csv, ids)

    assert segundo["columnas"]["prediccion"] == "prediccion_2"
    assert segundo["tabla"]["prediccion_2"].tolist() == pytest.approx([120])


def test_un_archivo_de_excel_en_latin1_se_lee_y_la_descarga_lleva_tildes(entrenar, ids):
    resultado = _predecir(entrenar(), "año,temp,linea\n1,20,L3\n", ids, codificacion="latin-1")

    contenido = prediccion.a_csv(resultado["tabla"])
    assert contenido.startswith(b"\xef\xbb\xbf")
    assert contenido.decode("utf-8-sig").splitlines()[0] == "año,temp,linea,prediccion,observaciones"


def test_se_audita_el_archivo_y_el_modelo_sin_copiar_datos(entrenar, ids, auditoria):
    benchmarking = entrenar()
    csv = "temp,linea\n20,L3\n20,SECRETO\n"

    _predecir(benchmarking, csv, ids)

    (evento,) = _de_prediccion(auditoria)
    assert (evento["accion"], evento["id_entidad"]) == ("PREDECIR_DATOS_NUEVOS", "nuevos.csv")
    assert "2 filas: 1 con predicción (0 con observaciones) y 1 sin predicción" in evento["detalles"]
    assert "modelo Lineal, entrenamiento 7" in evento["detalles"]
    assert hashlib.sha256(csv.encode()).hexdigest() in evento["detalles"]
    assert not any("SECRETO" in str(r) for r in auditoria)


@pytest.mark.parametrize("csv, mensaje", [
    ("temp,otra\n20,1\n", "le faltan columnas que el modelo usa: linea$"),
    ("temp,linea\n", "no tiene filas"),
    ("", "No se pudo predecir"),
])
def test_un_archivo_que_no_sirve_se_rechaza_y_se_audita(entrenar, ids, auditoria, csv, mensaje):
    with pytest.raises(ErrorDeOperacion, match=mensaje):
        _predecir(entrenar(), csv, ids)

    assert [r["accion"] for r in _de_prediccion(auditoria)] == ["ERROR_PREDICCION"]


def test_un_modelo_que_no_se_pudo_cargar_dice_por_que(entrenar, ids):
    benchmarking = entrenar()
    modelo = benchmarking["modelos_exitosos"][0]
    del modelo["modelo_objeto"]
    modelo["error_carga"] = "La firma no coincide"

    with pytest.raises(ErrorDeOperacion, match="La firma no coincide"):
        _predecir(benchmarking, "temp,linea\n20,L3\n", ids)


# ── Página ───────────────────────────────────────────────────────────────────

def _pagina(benchmarking, modelo="Lineal"):
    pagina = AppTest.from_file(PAGINA, default_timeout=60)
    for clave, valor in {"usuario_id": 7, "id_sesion": "s", "resultados_benchmarking": benchmarking,
                         "modelo_elegido": {"modelo_recomendado": {"nombre": modelo}, "criterio_usado": "r2"}}.items():
        pagina.session_state[clave] = valor
    return pagina.run()


def _subir(pagina, csv):
    pagina.file_uploader[0].upload("nuevos.csv", csv, "text/csv").run()
    return next(b for b in pagina.button if b.label == "Predecir").click().run()


def test_la_pagina_predice_y_al_redibujar_no_repite_la_auditoria(entrenar, auditoria):
    pagina = _pagina(entrenar())
    assert pagina.dataframe[0].value["Contenido"].tolist() == ["Número", "Categoría: L1, L2, L3"]
    assert next(b for b in pagina.button if b.label == "Predecir").disabled

    _subir(pagina, b"temp,linea\n20,L3\n20,L9\n")
    pagina.run()

    assert not pagina.exception and not pagina.error
    assert [m.value for m in pagina.metric] == ["1 de 2", "0", "1"]
    assert pagina.dataframe[1].value.columns.tolist() == ["prediccion", "observaciones", "temp", "linea"]
    assert len(_de_prediccion(auditoria)) == 1


def test_un_error_reemplaza_al_resultado_anterior(entrenar):
    pagina = _subir(_pagina(entrenar()), b"temp,linea\n20,L3\n")
    assert pagina.metric

    _subir(pagina, b"temp\n20\n")

    assert not pagina.exception
    assert any("linea" in e.value for e in pagina.error)
    assert not pagina.metric


def test_un_entrenamiento_anterior_pide_volver_a_entrenar(entrenar):
    benchmarking = entrenar()
    del benchmarking["codificacion"]

    pagina = _pagina(benchmarking)

    assert not pagina.exception
    assert any("volver a entrenar" in w.value for w in pagina.warning)
    assert not pagina.file_uploader
    assert any(b.label == "Ir a Entrenar modelos" for b in pagina.button)


def test_en_la_app_el_error_sobrevive_al_redibujo_del_menu(entrenar, monkeypatch):
    """Al fallar tras una predicción, el paso 11 deja de estar hecho y app.py redibuja."""
    monkeypatch.setenv("AUTH_ADMIN_PASSWORD", "Descartable-prueba-1")
    monkeypatch.setenv("DB_BACKEND", "sqlite")
    benchmarking = entrenar()
    app = AppTest.from_file(str(Path(PAGINA).parents[2] / "app.py"), default_timeout=60)
    for clave, valor in {"logged_in": True, "usuario_nombre": "Ana", "usuario_rol": "usuario", "usuario_id": 1,
                         "resultados_benchmarking": benchmarking,
                         "modelo_elegido": {"modelo_recomendado": {"nombre": "Lineal"}, "criterio_usado": "r2"},
                         }.items():
        app.session_state[clave] = valor
    app.run()
    app.switch_page("pages/Prediccion/11_Predecir.py").run()

    def icono():
        return next(e.proto.icon for e in app.sidebar if e.type == "page_link" and e.proto.label.startswith("11."))

    _subir(app, b"temp,linea\n20,L3\n")
    assert not app.exception and app.metric
    assert icono() == ":material/check_circle:"

    _subir(app, b"temp\n20\n")
    assert not app.exception
    assert any("linea" in e.value for e in app.error)
    assert icono() != ":material/check_circle:"


@pytest.mark.parametrize("cantidad, final", [(5, "e"), (8, "e y 3 más")])
def test_con_muchas_categorias_solo_se_listan_las_primeras(cantidad, final):
    descripcion = {"tipo": "categoria", "principales": [], "conocidas": list("abcdefgh")[:cantidad]}

    assert codificacion.que_se_espera(descripcion) == f"Categoría: a, b, c, d, {final}"
