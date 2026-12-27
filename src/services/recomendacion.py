"""
Caso de uso: recomendar un modelo del benchmarking y registrar el que se elige.

La auditoría de la recomendación y de la elección se escribe solo aquí.
"""
from datetime import datetime

from src.audit.logger import log_audit
from src.database import modelos_db
from src.modelos import recomendador


def _auditar(accion: str, id_entidad: str, detalles: str, usuario, id_sesion: str) -> None:
    log_audit(
        usuario=usuario,
        accion=accion,
        entidad="Recomendar_Modelo",
        id_entidad=id_entidad,
        detalles=detalles,
        id_sesion=id_sesion,
    )


def recomendar(criterio: str, benchmarking: dict, usuario, id_sesion: str) -> dict:
    try:
        recomendacion = recomendador.recomendar_mejor_modelo(
            criterio=criterio, benchmarking=benchmarking, id_sesion=id_sesion, usuario=usuario
        )
    except Exception as e:
        _auditar("ERROR_RECOMENDACION", criterio, f"Error en recomendación: {e}", usuario, id_sesion)
        raise
    if not recomendacion.get("error"):  # el error ya lo auditó el recomendador
        _auditar("RECOMENDACION_MODELO", recomendacion["modelo_recomendado"]["nombre"],
                 f"Recomendación de modelo con criterio: {recomendacion['criterio_usado']}", usuario, id_sesion)
    return recomendacion


def armar_eleccion(nombre: str, benchmarking: dict, criterio: str):
    """La elección de un modelo, con la misma forma que una recomendación; None si no está entre los entrenados."""
    modelos = benchmarking["modelos_exitosos"]
    modelo = next((m for m in modelos if m["nombre"] == nombre), None)
    if modelo is None:
        return None
    return {
        "modelo_recomendado": modelo,
        "criterio_usado": criterio,
        "tipo_problema": benchmarking["tipo_problema"],
        "variable_objetivo": benchmarking["variable_objetivo"],
        "total_modelos_evaluados": len(modelos),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def seleccionar(nombre: str, comentarios: str, criterio: str, benchmarking: dict, *,
                usuario, id_usuario: int, id_sesion: str, alternativo: bool = False) -> dict:
    """
    Guarda en la base el modelo elegido para este entrenamiento y lo audita.

    Returns:
        dict: {'eleccion', 'mensaje', 'aviso'}. 'aviso' explica por qué la elección no quedó
        guardada (vale igual para la sesión) o es None.
    """
    eleccion = armar_eleccion(nombre, benchmarking, criterio)
    if eleccion is None:
        _auditar("ERROR_SELECCION", nombre, f"El modelo no está entre los entrenados: {nombre}", usuario, id_sesion)
        raise ValueError(f"El modelo '{nombre}' no está entre los entrenados")
    aviso = None
    try:
        modelos_db.guardar_seleccion_modelo(
            benchmarking.get("id"), nombre, criterio, comentarios, id_usuario, id_sesion
        )
    except Exception as e:  # no se relanza: se puede seguir trabajando con la elección en la sesión
        _auditar("ERROR_GUARDAR_SELECCION", nombre, f"No se pudo guardar la elección: {e}", usuario, id_sesion)
        aviso = f"La elección vale para esta sesión, pero no se pudo guardar: {e}"
    accion = "SELECCION_MODELO_ALTERNATIVO" if alternativo else "SELECCION_MODELO"
    _auditar(accion, nombre, f"Criterio: {criterio}. Comentarios: {comentarios}", usuario, id_sesion)
    return {"eleccion": eleccion, "mensaje": f"Modelo '{nombre}' seleccionado correctamente.", "aviso": aviso}


def eleccion_guardada(benchmarking: dict, id_usuario: int):
    """La última elección hecha para este entrenamiento, o None."""
    if not benchmarking.get("id"):
        return None
    fila = modelos_db.obtener_ultima_seleccion(benchmarking["id"], id_usuario)
    if not fila:
        return None
    return armar_eleccion(fila["modelo"], benchmarking, fila["criterio"])
