"""Caso de uso: recomendar un modelo del benchmarking y registrar el que se elige."""
from src.audit.logger import log_audit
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
    _auditar("RECOMENDACION_MODELO", criterio, f"Recomendación de modelo con criterio: {criterio}",
             usuario, id_sesion)
    return recomendacion


def seleccionar(nombre: str, comentarios: str, benchmarking: dict, usuario, id_sesion: str,
                alternativo: bool = False) -> dict:
    """
    Returns:
        dict: {'exito', 'mensaje'} o {'exito': False, 'error'}
    """
    try:
        resultado = recomendador.guardar_modelo_seleccionado(
            nombre_modelo=nombre, comentarios=comentarios, benchmarking=benchmarking,
            id_sesion=id_sesion, usuario=usuario,
        )
    except Exception as e:
        _auditar("ERROR_SELECCION", nombre, f"Error al seleccionar modelo: {e}", usuario, id_sesion)
        raise
    if resultado.get("exito"):
        if alternativo:
            _auditar("SELECCION_MODELO_ALTERNATIVO", nombre, f"Modelo alternativo seleccionado: {nombre}",
                     usuario, id_sesion)
        else:
            _auditar("SELECCION_MODELO", nombre, f"Modelo seleccionado: {nombre}", usuario, id_sesion)
    return resultado
