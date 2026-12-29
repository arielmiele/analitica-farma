"""
Sección del reporte con la ficha de reproducibilidad.
"""
from src.modelos import criterios
from src.modelos.reproducibilidad import LIBRERIAS
from src.reportes.pdf import _PDF, _fila, _s, _seccion
from src.reportes.secciones import _linea, _sin_datos, _subtitulo

SIN_DATO = "No registrado"

ALCANCE = (
    "Alcance: con los mismos datos (mismas correcciones y mismo orden de filas), la misma configuración "
    "y las mismas versiones, entrenar de nuevo debe dar los mismos resultados."
)
SIN_FICHA = (
    "Este entrenamiento es anterior a la ficha de reproducibilidad: no se asegura que se pueda repetir. "
    "Solo se muestra lo que quedó guardado con él."
)


def reproducibilidad(pdf: _PDF, benchmarking: dict, seleccion: dict) -> None:
    _seccion(pdf, "6. Ficha de reproducibilidad")
    if _sin_datos(pdf, benchmarking):
        return
    # Nada se completa con los valores actuales: podrían no ser los del entrenamiento
    guardada = benchmarking.get("ficha")
    pdf.set_font("Helvetica", "I", 9)
    _linea(pdf, ALCANCE if guardada else SIN_FICHA, alto=5)
    modelo = _modelo_elegido(seleccion)
    pdf.ln(2)
    _huella(pdf, benchmarking)
    _entorno(pdf, guardada or {}, modelo)
    _configuracion(pdf, benchmarking, guardada)
    _parametros(pdf, modelo)


def _modelo_elegido(seleccion) -> dict:
    modelo = seleccion.get("modelo_recomendado") if isinstance(seleccion, dict) else None
    return modelo if isinstance(modelo, dict) else {}


def _tabla(pdf: _PDF, titulo: str, filas: list) -> None:
    pdf.ln(2)
    _subtitulo(pdf, titulo)
    for etiqueta, valor in filas:
        _fila(pdf, etiqueta, SIN_DATO if valor is None else str(valor))


def _huella(pdf: _PDF, benchmarking: dict) -> None:
    _subtitulo(pdf, "Huella de los datos (SHA-256 de las predictoras y el objetivo):")
    pdf.set_font("Courier", "", 9)
    _linea(pdf, benchmarking.get("huella_origen") or SIN_DATO, alto=5)


def _entorno(pdf: _PDF, guardada: dict, modelo: dict) -> None:
    versiones = dict(guardada.get("versiones") or {})
    # Los entrenamientos anteriores solo anotaron la de scikit-learn, con cada modelo
    if not versiones:
        versiones["scikit-learn"] = modelo.get("metadatos", {}).get("version_sklearn")
    _tabla(pdf, "Entorno al entrenar:", [
        ("Fecha (UTC)", guardada.get("fecha") or modelo.get("metadatos", {}).get("fecha")),
        ("Semilla", guardada.get("semilla")),
        *[(nombre, versiones.get(nombre)) for nombre in ("Python", *LIBRERIAS)],
    ])


def _tratamiento_de_fechas(guardada) -> str:
    if not guardada:
        return SIN_DATO
    fechas = guardada.get("fechas")
    if not fechas:
        return "Sin columnas de fecha"
    return f"{fechas['opcion']}: {', '.join(map(str, fechas['columnas']))}"


def _configuracion(pdf: _PDF, benchmarking: dict, guardada) -> None:
    metrica = benchmarking.get("metrica_cv")
    predictoras = benchmarking.get("predictoras_seleccionadas")
    porcentaje = benchmarking.get("porcentaje_test")
    _tabla(pdf, "Configuracion:", [
        ("Tipo de problema", benchmarking.get("tipo_problema")),
        ("Variable objetivo", benchmarking.get("variable_objetivo")),
        ("Predictoras", ", ".join(sorted(map(str, predictoras))) if predictoras else None),
        ("Fechas", _tratamiento_de_fechas(guardada)),
        ("Filas", benchmarking.get("total_filas")),
        ("Datos de prueba", None if porcentaje is None else f"{porcentaje:g}%"),
        ("Métrica del orden", criterios.etiqueta(metrica) if metrica else None),
        ("Pliegues", (guardada or {}).get("pliegues")),
    ])


def _parametros(pdf: _PDF, modelo: dict) -> None:
    pdf.ln(2)
    if not modelo:
        _linea(pdf, "No hay un modelo elegido: no se informan parámetros.")
        return
    _subtitulo(pdf, _s(f"Parámetros del modelo elegido ({modelo.get('nombre', SIN_DATO)}):"))
    parametros = modelo.get("metadatos", {}).get("parametros")
    if not parametros:
        _linea(pdf, SIN_DATO)
        return
    pdf.set_font("Helvetica", "", 9)
    _linea(pdf, "Antes del modelo, los faltantes se completan con la media y las variables se escalan "
                "(StandardScaler), ambos ajustados con los datos de entrenamiento.", alto=5)
    for nombre, valor in sorted(parametros.items()):
        _fila(pdf, nombre, str(valor))
