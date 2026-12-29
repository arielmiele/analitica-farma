"""
Los pasos del flujo de trabajo y sus reglas: qué paso necesita a cuál y cuándo está hecho.

Lo usan el menú y el encabezado de cada página. Las reglas están acá, y no en cada página,
para que el progreso que se muestra y los bloqueos digan siempre lo mismo.
"""
from dataclasses import dataclass

from src.state.estado import estado


@dataclass(frozen=True)
class Paso:
    id: str
    titulo: str
    pagina: str  # archivo de la página, relativo a la raíz del proyecto
    seccion: str
    requisito: str | None = None  # paso que tiene que estar hecho antes
    opcional: bool = False  # no frena el avance ni cuenta como pendiente


PASOS = (
    Paso("cargar", "Cargar datos", "pages/Datos/01_Cargar_Datos.py", "Datos"),
    Paso("validar", "Validar datos", "pages/Datos/02_Validar_Datos.py", "Datos", "cargar"),
    Paso("analizar", "Analizar calidad", "pages/Datos/03_Analizar_Calidad.py", "Datos", "validar", True),
    # Configurar exige haber pasado por Validar: con tipos o fechas mal leídos, las predictoras salen mal
    Paso("configurar", "Configurar datos", "pages/Datos/04_Configurar_Datos.py", "Datos", "validar"),
    Paso("entrenar", "Entrenar modelos", "pages/Machine Learning/05_Entrenar_Modelos.py", "Modelos", "configurar"),
    Paso("evaluar", "Evaluar modelos", "pages/Machine Learning/06_Evaluar_Modelos.py", "Modelos", "entrenar", True),
    Paso("validacion_cruzada", "Validación cruzada", "pages/Machine Learning/07_Validacion_Cruzada.py",
         "Modelos", "entrenar", True),
    Paso("recomendar", "Recomendar modelo", "pages/Machine Learning/08_Recomendar_Modelo.py", "Modelos", "entrenar"),
    Paso("explicar", "Explicar modelo", "pages/Machine Learning/09_Explicar_Modelo.py", "Modelos", "recomendar", True),
    # El reporte lleva el modelo elegido; explicarlo es opcional
    Paso("reporte", "Generar reporte", "pages/Reportes/10_Reporte.py", "Reporte", "recomendar"),
    # Es usar el modelo ya elegido: el camino obligatorio termina en el reporte
    Paso("predecir", "Predecir con datos nuevos", "pages/Prediccion/11_Predecir.py", "Predicción", "recomendar", True),
)

_POR_ID = {p.id: p for p in PASOS}


def paso(id_paso):
    return _POR_ID[id_paso]


def numero(id_paso):
    """Posición del paso, empezando en 1."""
    return PASOS.index(_POR_ID[id_paso]) + 1


def hecho(id_paso, e=estado):
    """Si el paso ya dejó lo que el resto del flujo necesita."""
    if id_paso == "cargar":
        return e.df is not None
    if id_paso in ("evaluar", "validacion_cruzada"):
        return id_paso in e.pasos_vistos
    clave = _CLAVE_DE_HECHO[id_paso]
    return bool(getattr(e, clave))


_CLAVE_DE_HECHO = {
    "validar": "validacion_realizada",
    "analizar": "calidad_datos",
    "configurar": "configuracion_confirmada",
    "entrenar": "resultados_benchmarking",
    "recomendar": "modelo_final",
    "explicar": "interpretabilidad",
    "reporte": "reporte_generado",
    "predecir": "predicciones",
}


def faltante(id_paso, e=estado):
    """
    El paso previo que falta hacer, o None si este paso está disponible. Solo mira el requisito
    directo: un entrenamiento anterior abierto desde Evaluar no exige tener el dataset cargado.
    """
    requisito = _POR_ID[id_paso].requisito
    if requisito is None or hecho(requisito, e):
        return None
    return _POR_ID[requisito]


def trabajo_hecho_desde(id_paso, e=estado):
    """
    Los pasos ya hechos que vienen después de `id_paso`: lo que se perdería al cambiar ese paso.
    Sale del mismo `hecho()` que el menú, así que el aviso no puede contradecirlo.
    """
    return [p for p in PASOS[numero(id_paso):] if hecho(p.id, e)]


def siguiente(id_paso):
    """El próximo paso del camino principal; los opcionales se pueden visitar pero no se proponen."""
    for candidato in PASOS[numero(id_paso):]:
        if not candidato.opcional:
            return candidato
    return None


def contiguo(id_paso, desplazamiento):
    """El paso que está `desplazamiento` lugares antes (-1) o después (+1), en el orden del menú; None si no hay."""
    posicion = numero(id_paso) - 1 + desplazamiento
    return PASOS[posicion] if 0 <= posicion < len(PASOS) else None


def primero_pendiente(e=estado):
    """Por dónde seguir: el primer paso obligatorio sin hacer (el último si ya está todo)."""
    obligatorios = [p for p in PASOS if not p.opcional]
    return next((p for p in obligatorios if not hecho(p.id, e)), obligatorios[-1])
