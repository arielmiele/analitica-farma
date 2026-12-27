"""El negocio y la base de datos funcionan sin Streamlit."""
import ast
import os
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
CON_STREAMLIT = {"ui", "state"}  # carpetas de src/ que pertenecen a la interfaz


def _modulos_sin_interfaz():
    return [
        archivo
        for archivo in (RAIZ / "src").rglob("*.py")
        if archivo.relative_to(RAIZ / "src").parts[0] not in CON_STREAMLIT
    ]


def _importados(archivo):
    for nodo in ast.walk(ast.parse(archivo.read_text(encoding="utf-8-sig"))):
        if isinstance(nodo, ast.Import):
            yield from (a.name for a in nodo.names)
        elif isinstance(nodo, ast.ImportFrom) and nodo.module:
            yield nodo.module


def test_solo_la_interfaz_importa_streamlit():
    infractores = [
        archivo.relative_to(RAIZ).as_posix()
        for archivo in _modulos_sin_interfaz()
        if any(nombre.split(".")[0] == "streamlit" for nombre in _importados(archivo))
    ]

    assert infractores == []


def test_solo_el_adaptador_lee_st_secrets():
    archivos = [RAIZ / "app.py", *(RAIZ / "pages").rglob("*.py"), *(RAIZ / "src").rglob("*.py")]

    lectores = {
        archivo.relative_to(RAIZ).as_posix()
        for archivo in archivos
        for nodo in ast.walk(ast.parse(archivo.read_text(encoding="utf-8-sig")))
        if isinstance(nodo, ast.Attribute) and nodo.attr == "secrets"
        and isinstance(nodo.value, ast.Name) and nodo.value.id == "st"
    }

    assert lectores == {"src/state/secretos.py"}


def test_el_negocio_se_importa_y_ejecuta_con_streamlit_bloqueado(tmp_path):
    """En un proceso aparte, porque en el de los tests Streamlit ya está importado."""
    modulos = [
        ".".join(a.relative_to(RAIZ).with_suffix("").parts).removesuffix(".__init__")
        for a in _modulos_sin_interfaz()
    ]
    programa = f"""
import importlib, sys
from pathlib import Path
sys.modules["streamlit"] = None  # cualquier import de streamlit falla
for modulo in {modulos!r}:
    importlib.import_module(modulo)

import pandas as pd
from src.database import sqlite_conn
sqlite_conn.DB_PATH = Path({str(tmp_path / "capas.db")!r})
from src.datos.cargador import cargar_datos_entrada
from src.datos.formateador import persistir_dataframe

df = pd.DataFrame({{"a": [1, 2], "objetivo": [3, 4]}})
X, y = cargar_datos_entrada(df, id_sesion="s", usuario="u")
assert list(X.columns) == ["a"] and list(y) == [3, 4]
estado = {{}}
assert persistir_dataframe(df, estado, id_sesion="s", usuario="u")["success"]
assert estado["df"] is df
"""
    resultado = subprocess.run(
        [sys.executable, "-c", programa],
        cwd=RAIZ,
        env={**os.environ, "DB_BACKEND": "sqlite"},
        capture_output=True,
        text=True,
    )

    assert resultado.returncode == 0, resultado.stderr


def test_ningun_modulo_supera_600_lineas():
    largos = {
        archivo.relative_to(RAIZ).as_posix(): lineas
        for archivo in (RAIZ / "src").rglob("*.py")
        if (lineas := len(archivo.read_text(encoding="utf-8-sig").splitlines())) > 600
    }

    assert largos == {}


def test_las_interpretaciones_y_el_preprocesamiento_no_dibujan():
    for modulo in ("interpretaciones", "preprocesamiento"):
        importados = {n.split(".")[0] for n in _importados(RAIZ / "src" / "modelos" / f"{modulo}.py")}

        assert not importados & {"matplotlib", "seaborn", "streamlit"}


def test_las_paginas_del_modelado_no_calculan_ni_tocan_la_base():
    paginas = ["05_Entrenar_Modelos", "06_Evaluar_Modelos", "08_Recomendar_Modelo"]
    for pagina in paginas:
        archivo = RAIZ / "pages" / "Machine Learning" / f"{pagina}.py"
        importados = list(_importados(archivo))

        assert not {"numpy", "pandas", "matplotlib.pyplot"} & set(importados), pagina
        assert not [m for m in importados if m.startswith("src.database")], pagina


def test_ninguna_pagina_supera_600_lineas():
    largas = [
        archivo.name
        for archivo in (RAIZ / "pages").rglob("*.py")
        if len(archivo.read_text(encoding="utf-8-sig").splitlines()) > 600
    ]

    assert largas == []


def test_la_interfaz_de_sesion_no_importa_la_base():
    assert not [m for m in _importados(RAIZ / "src" / "state" / "session_manager.py")
                if m.startswith("src.database")]
