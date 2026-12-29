"""
Los mensajes de éxito se ven aunque app.py redibuje porque cambió el menú.

Se prueba con app.py y no con la página sola, porque ese redibujo está allí.
"""
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.database import modelos_db

APP = str(Path(__file__).parent.parent / "app.py")


@pytest.fixture
def abrir(monkeypatch):
    monkeypatch.setenv("AUTH_ADMIN_PASSWORD", "Descartable-prueba-1")
    monkeypatch.setenv("DB_BACKEND", "sqlite")
    monkeypatch.setattr(modelos_db, "guardar_seleccion_modelo", lambda *_: None)

    def _abrir(pagina, **claves):
        app = AppTest.from_file(APP, default_timeout=60)
        sesion = {"logged_in": True, "usuario_nombre": "Ana", "usuario_rol": "admin", "usuario_id": 1,
                  "id_sesion": "s", "filename": "x.csv", **claves}
        for clave, valor in sesion.items():
            app.session_state[clave] = valor
        app.run()
        return app.switch_page(pagina).run()

    return _abrir


def _pulsar(app, texto):
    return next(b for b in app.button if b.label == texto).click().run()


def _exitos(app):
    return [s.value for s in app.success]


def _modelo(nombre):
    return {"nombre": nombre, "tiempo_entrenamiento": 0.1, "metricas": {"r2": 0.9, "rmse": 1.0, "mae": 1.0, "mse": 1.0, "cv_score_media": 0.9, "cv_score_std": 0.1}}


def _recomendar(abrir):
    resultados = {
        "tipo_problema": "regresion", "variable_objetivo": "y", "total_modelos": 1,
        "modelos_exitosos": [_modelo("Ridge")], "modelos_fallidos": [], "mejor_modelo": _modelo("Ridge"),
    }
    return abrir(
        "pages/Machine Learning/08_Recomendar_Modelo.py", df=pd.DataFrame({"y": [1, 2]}), validacion_realizada=True,
        configuracion_confirmada=("c",), resultados_benchmarking=resultados,
    )


def test_en_validar_el_aviso_de_eliminar_duplicados_se_ve(abrir, auditoria):
    app = abrir("pages/Datos/02_Validar_Datos.py", df=pd.DataFrame({"a": [1, 1, 2], "b": [3, 3, 4]}))

    app = _pulsar(_pulsar(app, "Eliminar duplicados"), "Eliminar")

    assert not app.exception
    assert any("Se eliminaron 1 filas duplicadas" in m for m in _exitos(app))
    assert sum(r["accion"] == "ELIMINACION_DUPLICADOS" for r in auditoria) == 1
    filas = len(auditoria)
    app.run()
    assert not any("Se eliminaron" in m for m in _exitos(app))  # se muestra una sola vez
    assert len(auditoria) == filas


def test_al_elegir_un_modelo_la_confirmacion_y_la_linea_del_elegido_se_ven(abrir, auditoria):
    app = _pulsar(_recomendar(abrir), "Usar este modelo")

    assert not app.exception
    assert "Modelo 'Ridge' seleccionado correctamente." in _exitos(app)
    assert any("Modelo elegido: **Ridge**" in i.value for i in app.main.info)
    assert sum(r["accion"] == "SELECCION_MODELO" for r in auditoria) == 1
    app.run()
    assert not any("seleccionado" in m for m in _exitos(app))


def test_recien_pedida_la_recomendacion_se_confirma_y_despues_es_la_ultima(abrir, auditoria):
    app = _pulsar(_recomendar(abrir), "Obtener recomendación")

    assert "Recomendación completada con éxito." in _exitos(app)
    assert not any("última recomendación" in i.value for i in app.info)
    app.run()
    assert any("última recomendación" in i.value for i in app.info)
    assert sum(r["accion"] == "RECOMENDACION_MODELO" for r in auditoria) == 1
