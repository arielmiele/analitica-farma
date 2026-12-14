"""Ninguna función sin quien la llame y ningún import de algo que ya no existe."""
import ast
import importlib.util
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]

# Las llama una librería por su nombre; en el proyecto no aparece la llamada
LLAMADAS_POR_LIBRERIAS = {
    "footer",  # fpdf, al cerrar cada página del reporte
    "emit",  # logging, en el handler de auditoría
}


def funciones_sin_referencias(fuentes):
    """
    Nombres de función que ningún código usa fuera de su propio cuerpo.

    Un import no cuenta como uso. Compara por nombre, así que dos funciones
    homónimas se ocultan entre sí.
    """
    definidas, usos, alias = [], [], {}
    for codigo in fuentes:
        arbol = ast.parse(codigo)
        for nodo in ast.walk(arbol):
            if isinstance(nodo, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not nodo.name.startswith("__"):
                    definidas.append(nodo)
            elif isinstance(nodo, ast.Name):
                usos.append((nodo.id, nodo))
            elif isinstance(nodo, ast.Attribute):
                usos.append((nodo.attr, nodo))
            elif isinstance(nodo, ast.alias) and nodo.asname:
                alias[nodo.asname] = nodo.name

    sin_uso = set()
    for funcion in definidas:
        propios = {id(nodo) for nodo in ast.walk(funcion)}
        if not any(
            alias.get(nombre, nombre) == funcion.name and id(nodo) not in propios
            for nombre, nodo in usos
        ):
            sin_uso.add(funcion.name)
    return sin_uso


def archivos_de_la_app():
    return [RAIZ / "app.py", *(RAIZ / "pages").rglob("*.py"), *(RAIZ / "src").rglob("*.py")]


def test_no_hay_funciones_sin_referencias():
    fuentes = [archivo.read_text(encoding="utf-8-sig") for archivo in archivos_de_la_app()]

    # Igualdad y no resta: una excepción que deja de hacer falta también avisa
    assert funciones_sin_referencias(fuentes) == LLAMADAS_POR_LIBRERIAS


def test_el_detector_no_se_conforma_con_un_import_ni_con_la_recursion():
    fuentes = [
        "def usada(): pass\ndef importada(): pass\ndef recursiva(): recursiva()\n",
        "from modulo import importada, usada as otra\notra()\n",
    ]

    assert funciones_sin_referencias(fuentes) == {"importada", "recursiva"}


def test_todo_lo_que_se_importa_del_proyecto_existe():
    """Las páginas no se importan en los tests: un nombre borrado recién fallaría al abrirlas."""
    faltantes = []
    for archivo in archivos_de_la_app():
        for nodo in ast.walk(ast.parse(archivo.read_text(encoding="utf-8-sig"))):
            if not isinstance(nodo, ast.ImportFrom):
                continue
            if nodo.level:
                paquete = ".".join(archivo.relative_to(RAIZ).parts[: -nodo.level])
                modulo = f"{paquete}.{nodo.module}" if nodo.module else paquete
            elif nodo.module.split(".")[0] == "src":
                modulo = nodo.module
            else:
                continue
            importado = importlib.import_module(modulo)
            faltantes += [
                f"{archivo.name}: {modulo}.{a.name}"
                for a in nodo.names
                if not hasattr(importado, a.name)
                and importlib.util.find_spec(f"{modulo}.{a.name}") is None
            ]

    assert faltantes == []
