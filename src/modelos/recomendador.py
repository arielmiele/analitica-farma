"""
Módulo para la recomendación del mejor modelo de machine learning.
"""
from datetime import datetime
from typing import Dict
from src.audit.logger import log_audit
from src.modelos import criterios

def recomendar_mejor_modelo(
    benchmarking: Dict,
    criterio: str,
    id_sesion: str,
    usuario: str
) -> Dict:
    """
    Recomienda el mejor modelo según un criterio, con los puntajes de validación cruzada.
    
    Args:
        benchmarking (Dict): Resultados del benchmarking con modelos exitosos
        criterio (str): Una de las claves de criterios.disponibles(benchmarking)
        id_sesion (str): ID de la sesión actual para trazabilidad
        usuario (str): Usuario que ejecuta la operación
    Returns:
        Dict: Información del modelo recomendado
    """
    try:
        if not benchmarking['modelos_exitosos']:
            return {"error": "No hay modelos exitosos en el benchmarking."}
        modelo_recomendado = criterios.ordenar(benchmarking['modelos_exitosos'], criterio, benchmarking)[0]
        if criterios.puntaje(modelo_recomendado, criterio, benchmarking) is None:
            return {"error": "Ningún modelo tiene puntaje de validación cruzada para ese criterio."}
        return {
            "modelo_recomendado": modelo_recomendado,
            "metrica": criterio,
            # Con el origen del dato: en las elecciones guardadas antes, «accuracy» era de prueba
            "criterio_usado": criterios.en_validacion_cruzada(criterio),
            "tipo_problema": benchmarking['tipo_problema'],
            "variable_objetivo": benchmarking['variable_objetivo'],
            "total_modelos_evaluados": len(benchmarking['modelos_exitosos']),
            "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
    except Exception as e:
        log_audit(
            usuario=usuario,
            accion="ERROR_RECOMENDAR_MODELO",
            entidad="recomendador",
            id_entidad="N/A",
            detalles=f"Error al recomendar modelo: {str(e)}",
            id_sesion=id_sesion
        )
        return {"error": str(e)}
