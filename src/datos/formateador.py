"""
Módulo para actualizar el DataFrame activo de la sesión.
"""
from collections.abc import MutableMapping
from src.audit.logger import log_audit

def persistir_dataframe(df, estado: MutableMapping, id_sesion, usuario):
    """
    Actualiza el DataFrame activo para que toda la app use la versión más reciente.
    Args:
        df (pd.DataFrame): DataFrame actualizado
        estado (MutableMapping): donde vive el dataset activo (en la app, st.session_state)
        id_sesion (str): ID de sesión para trazabilidad
        usuario (str): Usuario que ejecuta la acción
    Returns:
        dict: {'success': bool, 'message': str, 'error': str (opcional)}
    """
    try:
        estado['df'] = df
        log_audit(
            accion="PERSISTIR_DATAFRAME",
            entidad="formateador",
            id_entidad="N/A",
            detalles="DataFrame actualizado en memoria correctamente.",
            id_sesion=id_sesion,
            usuario=usuario
        )
        return {
            'success': True,
            'message': 'DataFrame actualizado en memoria correctamente.'
        }
    except Exception as e:
        log_audit(
            accion="ERROR_PERSISTIR_DATAFRAME",
            entidad="formateador",
            id_entidad="N/A",
            detalles=f"Error al actualizar el DataFrame en memoria: {str(e)}",
            id_sesion=id_sesion,
            usuario=usuario
        )
        return {
            'success': False,
            'message': 'Error al actualizar el DataFrame en memoria.',
            'error': str(e)
        }
