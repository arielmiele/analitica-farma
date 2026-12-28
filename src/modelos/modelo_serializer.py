"""
Módulo para manejar la serialización y deserialización de modelos de machine learning.
Proporciona funciones para convertir modelos de scikit-learn a formatos serializables
y viceversa, permitiendo su almacenamiento en JSON y bases de datos.

Cada modelo se firma con HMAC-SHA256 y una clave que no está en la base. joblib.load puede
ejecutar código, así que solo se llama sobre contenido cuya firma coincide.
"""
import joblib
import base64
import hashlib
import hmac
import io
from typing import Any, Dict, Optional
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline
from src.audit.logger import log_audit
from src.config import ajustes
from src.database.formatos import ahora_utc
from src.errores import ErrorDeOperacion


def nombre_estimador(modelo: Any) -> str:
    """Algoritmo del modelo, para la auditoría: lo guardado es un Pipeline que incluye la imputación y el escalado."""
    if isinstance(modelo, Pipeline):
        modelo = modelo[-1]
    return type(modelo).__name__


def huella_datos(X: pd.DataFrame, y: pd.Series) -> str:
    """Identifica los datos de entrenamiento por su contenido: un CSV subido no tiene id."""
    huella = hashlib.sha256(",".join(map(str, [*X.columns, y.name])).encode())
    for datos in (X, y):
        huella.update(pd.util.hash_pandas_object(datos, index=False).values.tobytes())
    return huella.hexdigest()


def firmar(serializado: str) -> str:
    """HMAC-SHA256 del modelo serializado; lanza ErrorDeOperacion si no hay clave."""
    clave = ajustes.clave_modelos()
    if not clave:
        raise ErrorDeOperacion("Falta configurar `model_key`, la clave que firma los modelos")
    return hmac.new(clave.encode(), str(serializado).encode(), hashlib.sha256).hexdigest()


def _verificar(serializado: str, firma: Optional[str], id_sesion: str, usuario: str) -> None:
    """Lanza ErrorDeOperacion, y lo audita, si no se puede asegurar que el contenido es el guardado."""
    try:
        if not firma:
            raise ErrorDeOperacion("El modelo guardado no tiene firma. Volver a entrenar")
        if not hmac.compare_digest(firmar(serializado).encode(), str(firma).encode()):
            raise ErrorDeOperacion(
                "La firma del modelo guardado no coincide: cambió su contenido o la `model_key`. Volver a entrenar"
            )
    except ErrorDeOperacion as e:
        log_audit(
            usuario=usuario,
            accion="MODELO_NO_VERIFICADO",
            entidad="modelo_serializer",
            id_entidad="N/A",
            detalles=str(e),
            id_sesion=id_sesion
        )
        raise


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
        firmar("")  # sin clave, guardarlo no sirve: después no se podría cargar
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


def deserializar_modelo(
    serialized_model: str, firma: Optional[str], id_sesion: str, usuario: str,
    version_sklearn: Optional[str] = None,
) -> Any:
    """
    Deserializa un modelo desde su representación base64.
    
    Args:
        serialized_model (str): Representación base64 del modelo serializado
        firma (str): La que se guardó junto al modelo
        id_sesion (str): ID de la sesión actual para trazabilidad
        usuario (str): Usuario que ejecuta la operación
        version_sklearn (str): Versión con la que se guardó, para anotar si difiere
    Returns:
        Any: El modelo deserializado
    Raises:
        ErrorDeOperacion: si la firma no coincide o no se puede reconstruir
    """
    _verificar(serialized_model, firma, id_sesion, usuario)
    detalles = "Modelo deserializado correctamente"
    if version_sklearn and version_sklearn != sklearn.__version__:
        detalles += f". Se guardó con scikit-learn {version_sklearn} y se carga con {sklearn.__version__}"
    try:
        buffer = io.BytesIO(base64.b64decode(serialized_model))
        modelo = joblib.load(buffer)
        log_audit(
            usuario=usuario,
            accion="DESERIALIZACION_MODELO_OK",
            entidad="modelo_serializer",
            id_entidad=nombre_estimador(modelo),
            detalles=detalles,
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


def _serializar_en(modelo: Dict, id_dataset: Optional[str], id_sesion: str, usuario: str) -> None:
    """Reemplaza el objeto por su versión serializada; un fallo queda anotado y no afecta a los demás."""
    try:
        objeto = modelo['modelo_objeto']
        modelo['modelo_serializado'] = serializar_modelo(objeto, id_sesion, usuario)
        modelo['firma'] = firmar(modelo['modelo_serializado'])
        estimador = objeto[-1] if isinstance(objeto, Pipeline) else objeto
        modelo['metadatos'] = {
            "version_sklearn": sklearn.__version__,
            "fecha": ahora_utc(),
            "id_dataset": id_dataset,
            "parametros": estimador.get_params(),
        }
        modelo['tiene_modelo_objeto'] = True
    except ErrorDeOperacion as e:
        modelo['error_serializacion'] = str(e)
    del modelo['modelo_objeto']  # no se puede guardar como JSON


def _deserializar_en(modelo: Dict, id_sesion: str, usuario: str) -> None:
    """Reconstruye el objeto; un fallo queda anotado y no afecta a los demás."""
    if 'modelo_serializado' not in modelo or not modelo.get('tiene_modelo_objeto', False):
        return
    try:
        modelo['modelo_objeto'] = deserializar_modelo(
            modelo['modelo_serializado'], modelo.get('firma'), id_sesion, usuario,
            version_sklearn=modelo.get('metadatos', {}).get('version_sklearn'),
        )
    except ErrorDeOperacion as e:
        modelo['error_carga'] = str(e)
    del modelo['modelo_serializado']


# Lo que ocupa un modelo guardado, frente a sus métricas
_CONTENIDO_MODELO = ('modelo_objeto', 'modelo_serializado', 'firma', 'tiene_modelo_objeto')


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
    id_dataset = resultados.get('id_dataset')
    for modelo in resultados_serializables.get('modelos_exitosos', []):
        if 'modelo_objeto' in modelo:
            _serializar_en(modelo, id_dataset, id_sesion, usuario)
    # El mejor ya está en la lista: repetir su modelo podía duplicar lo que se guarda
    mejor_modelo = resultados_serializables.get('mejor_modelo')
    if mejor_modelo:
        resultados_serializables['mejor_modelo'] = {
            clave: valor for clave, valor in mejor_modelo.items() if clave not in _CONTENIDO_MODELO
        }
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
    # El de la lista, que ya está cargado. Los guardados antes de PEN-15 repetían el modelo: se ignora
    mejor_modelo = resultados_reconstruidos.get('mejor_modelo')
    if mejor_modelo:
        resultados_reconstruidos['mejor_modelo'] = next(
            (m for m in resultados_reconstruidos.get('modelos_exitosos', [])
             if m.get('nombre') == mejor_modelo.get('nombre')),
            mejor_modelo,
        )
    return resultados_reconstruidos
