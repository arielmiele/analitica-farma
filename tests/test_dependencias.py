"""
requirements.txt declara lo que el código importa, y los CSV se leen en las dos codificaciones habituales.
"""
import ast
import io
import re
import sys
from pathlib import Path

import pytest

from src.datos.cargador import cargar_datos_desde_csv

RAIZ = Path(__file__).parent.parent
# Nombre con el que se importa -> nombre con el que se instala, cuando difieren
PAQUETE = {"sklearn": "scikit-learn", "fpdf": "fpdf2", "streamlit_authenticator": "streamlit-authenticator"}


def _importados():
    archivos = [RAIZ / "app.py", *(RAIZ / "src").rglob("*.py"), *(RAIZ / "pages").rglob("*.py")]
    modulos = set()
    for archivo in archivos:
        for nodo in ast.walk(ast.parse(archivo.read_text(encoding="utf-8-sig"))):
            if isinstance(nodo, ast.Import):
                modulos |= {alias.name.split(".")[0] for alias in nodo.names}
            elif isinstance(nodo, ast.ImportFrom) and nodo.level == 0:
                modulos.add(nodo.module.split(".")[0])
    return modulos - set(sys.stdlib_module_names) - {"src"}


def test_todo_paquete_importado_esta_declarado():
    requisitos = (RAIZ / "requirements.txt").read_text(encoding="utf-8")
    declarados = set(re.findall(r"^([A-Za-z0-9_.-]+)==", requisitos, re.MULTILINE))

    faltan = {PAQUETE.get(modulo, modulo) for modulo in _importados()} - declarados

    assert not faltan


@pytest.mark.parametrize("codificacion", ["utf-8", "utf-8-sig", "latin-1"])
def test_un_csv_con_tildes_se_lee_igual_en_cualquier_codificacion(codificacion):
    archivo = io.BytesIO("línea,año\nenvasado rápido,2024\n".encode(codificacion))
    archivo.name = "sintetico.csv"

    df, metadatos = cargar_datos_desde_csv(archivo, id_sesion="sesion-test", usuario="usuario-test")

    assert "error" not in metadatos
    assert df.columns.tolist() == ["línea", "año"]
    assert df.iloc[0, 0] == "envasado rápido"
