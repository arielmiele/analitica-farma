"""
Módulo para manejar la serialización y deserialización de modelos de machine learning.
Proporciona funciones para convertir modelos de scikit-learn a formatos serializables
y viceversa, permitiendo su almacenamiento en JSON y bases de datos.
"""
import joblib
import base64
import io
from typing import Any, Dict
from sklearn.pipeline import Pipeline
from src.audit.logger import log_audit
from src.errores import ErrorDeOperacion


def nombre_estimador(modelo: Any) -> str:
    """Algoritmo del modelo, para la auditoría: lo guardado es un Pipeline que incluye el escalado."""
    if isinstance(modelo, Pipeline):
        modelo = modelo[-1]
    return type(modelo).__name__


def serializar_modelo(modelo: Any, id_sesion: str, usuario: str) -> str:
    """
    Serializa un modelo de scikit-learn a una cadena base64 que se puede almacenar en JSON.
    
    Args:
        modelo: El objeto modelo de scikit-learn a serializar
        id_sesion (str): ID de la sesión actual para trazabilidad
        usuario (str): Usuario que ejecuta la operación
    Returns:
        str: Representación base64 del modelo serializado
    Raises:
        ErrorDeOperacion: si no se puede serializar
    """
    try:
        buffer = io.BytesIO()
        joblib.dump(modelo, buffer, compress=3)
        serialized_model = base64.b64encode(buffer.getvalue()).decode('utf-8')
        log_audit(
            usuario=usuario,
            accion="SERIALIZACION_MODELO_OK",
            entidad="modelo_serializer",
            id_entidad=nombre_estimador(modelo),
            detalles=f"Modelo serializado correctamente ({len(serialized_model)} bytes)",
            id_sesion=id_sesion
        )
        return serialized_model
    except Exception as e:
        log_audit(
            usuario=usuario,
            accion="ERROR_SERIALIZAR_MODELO",
            entidad="modelo_serializer",
            id_entidad=nombre_estimador(modelo),
            detalles=f"Error al serializar modelo: {str(e)}",
            id_sesion=id_sesion
        )
        raise ErrorDeOperacion(f"No se pudo serializar el modelo: {e}") from e


def deserializar_modelo(serialized_model: str, id_sesion: str, usuario: str) -> Any:
    """
    Deserializa un modelo desde su representación base64.
    
    Args:
        serialized_model (str): Representación base64 del modelo serializado
        id_sesion (str): ID de la sesión actual para trazabilidad
        usuario (str): Usuario que ejecuta la operación
    Returns:
        Any: El modelo deserializado
    Raises:
        ErrorDeOperacion: si no se puede reconstruir
    """
    try:
        buffer = io.BytesIO(base64.b64decode(serialized_model))
        modelo = joblib.load(buffer)
        log_audit(
            usuario=usuario,
            accion="DESERIALIZACION_MODELO_OK",
            entidad="modelo_serializer",
            id_entidad=nombre_estimador(modelo),
            detalles="Modelo deserializado correctamente",
            id_sesion=id_sesion
        )
        return modelo
    except Exception as e:
        log_audit(
            usuario=usuario,
            accion="ERROR_DESERIALIZAR_MODELO",
            entidad="modelo_serializer",
            id_entidad="N/A",
            detalles=f"Error al deserializar modelo: {str(e)}",
            id_sesion=id_sesion
        )
        raise ErrorDeOperacion(f"No se pudo reconstruir el modelo guardado: {e}") from e


def _serializar_en(modelo: Dict, id_sesion: str, usuario: str) -> None:
    """Reemplaza el objeto por su versión serializada; un fallo queda anotado y no afecta a los demás."""
    try:
        modelo['modelo_serializado'] = serializar_modelo(modelo['modelo_objeto'], id_sesion, usuario)
        modelo['tiene_modelo_objeto'] = True
    except ErrorDeOperacion as e:
        modelo['error_serializacion'] = str(e)
    del modelo['modelo_objeto']  # no se puede guardar como JSON


def _deserializar_en(modelo: Dict, id_sesion: str, usuario: str) -> None:
    """Reconstruye el objeto; un fallo queda anotado y no afecta a los demás."""
    if 'modelo_serializado' not in modelo or not modelo.get('tiene_modelo_objeto', False):
        return
    try:
        modelo['modelo_objeto'] = deserializar_modelo(modelo['modelo_serializado'], id_sesion, usuario)
    except ErrorDeOperacion as e:
        modelo['error_carga'] = str(e)
    del modelo['modelo_serializado']


def serializar_modelos_benchmarking(resultados: Dict, id_sesion: str, usuario: str) -> Dict:
    """
    Prepara los resultados del benchmarking para serialización JSON,
    convirtiendo modelos a formatos serializables.
    
    Args:
        resultados (Dict): Resultados del benchmarking con objetos modelo
        id_sesion (str): ID de la sesión actual para trazabilidad
        usuario (str): Usuario que ejecuta la operación
    Returns:
        Dict: Resultados preparados para serialización JSON
    """
    resultados_serializables = resultados.copy()
    for modelo in resultados_serializables.get('modelos_exitosos', []):
        if 'modelo_objeto' in modelo:
            _serializar_en(modelo, id_sesion, usuario)
    mejor_modelo = resultados_serializables.get('mejor_modelo')
    if mejor_modelo and 'modelo_objeto' in mejor_modelo:
        _serializar_en(mejor_modelo, id_sesion, usuario)
    return resultados_serializables


def deserializar_modelos_benchmarking(resultados: Dict, id_sesion: str, usuario: str) -> Dict:
    """
    Reconstruye los objetos modelo a partir de sus representaciones serializadas
    en los resultados del benchmarking.
    
    Args:
        resultados (Dict): Resultados del benchmarking con modelos serializados
        id_sesion (str): ID de la sesión actual para trazabilidad
        usuario (str): Usuario que ejecuta la operación
    Returns:
        Dict: Resultados con objetos modelo reconstruidos
    """
    resultados_reconstruidos = resultados.copy()
    for modelo in resultados_reconstruidos.get('modelos_exitosos', []):
        _deserializar_en(modelo, id_sesion, usuario)
    _deserializar_en(resultados_reconstruidos.get('mejor_modelo', {}), id_sesion, usuario)
    return resultados_reconstruidos
