import pandas as pd
from typing import List, Dict, Any, Optional
from src.audit.logger import log_audit

def detectar_duplicados(df: pd.DataFrame, id_sesion: str, usuario: str, columnas: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Detecta registros duplicados en un DataFrame basado en columnas específicas.
    
    Args:
        df: DataFrame a analizar
        id_sesion: ID de sesión para trazabilidad
        usuario: Usuario que ejecuta la acción
        columnas: Lista de columnas para buscar duplicados. Si es None, usa todas las columnas.
    
    Returns:
        Diccionario con información sobre duplicados encontrados:
        - cantidad: Número de filas duplicadas
        - porcentaje: Porcentaje de filas duplicadas respecto al total
        - grupos_duplicados: DataFrame con información sobre los grupos de duplicados
        - indices: Índices de las filas duplicadas (excepto la primera ocurrencia)
    """
    try:
        # Si no se especifican columnas, usar todas
        if columnas is None or len(columnas) == 0:
            columnas = df.columns.tolist()
        
        # Verificar que las columnas existan en el DataFrame
        columnas_existentes = [col for col in columnas if col in df.columns]
        if len(columnas_existentes) == 0:
            log_audit(
                accion="ERROR_COLUMNAS_DUPLICADOS",
                entidad="limpiador",
                id_entidad="N/A",
                detalles="No se encontraron las columnas especificadas en el DataFrame",
                id_sesion=id_sesion,
                usuario=usuario
            )
            return {
                'error': 'No se encontraron las columnas especificadas en el DataFrame',
                'cantidad': 0,
                'porcentaje': 0,
                'grupos_duplicados': pd.DataFrame(),
                'indices': []
            }
        
        # Identificar duplicados
        duplicados = df.duplicated(subset=columnas_existentes, keep='first')
        cantidad_duplicados = duplicados.sum()
        porcentaje_duplicados = (cantidad_duplicados / len(df)) * 100
        
        # Obtener índices de duplicados (excluyendo la primera ocurrencia)
        indices_duplicados = df[duplicados].index.tolist()
        
        # Crear DataFrame con información de grupos de duplicados
        grupos = pd.DataFrame()
        
        if cantidad_duplicados > 0:
            # Agrupar por las columnas seleccionadas y contar ocurrencias
            # dropna=False: sin él, las filas repetidas que tienen algún nulo no aparecen en los grupos
            conteo_grupo = df.groupby(columnas_existentes, observed=True, dropna=False).size().reset_index(name='conteo')
            # Filtrar solo los grupos con más de una ocurrencia
            grupos = conteo_grupo[conteo_grupo['conteo'] > 1].sort_values('conteo', ascending=False)
            log_audit(
                accion="DUPLICADOS_DETECTADOS",
                entidad="limpiador",
                id_entidad="N/A",
                detalles=f"{cantidad_duplicados} duplicados detectados en columnas {columnas_existentes}",
                id_sesion=id_sesion,
                usuario=usuario
            )
        else:
            log_audit(
                accion="SIN_DUPLICADOS",
                entidad="limpiador",
                id_entidad="N/A",
                detalles=f"No se detectaron duplicados en columnas {columnas_existentes}",
                id_sesion=id_sesion,
                usuario=usuario
            )
        
        return {
            'cantidad': cantidad_duplicados,
            'porcentaje': porcentaje_duplicados,
            'grupos_duplicados': grupos,
            'indices': indices_duplicados
        }
    except Exception as e:
        log_audit(
            accion="ERROR_DETECTAR_DUPLICADOS",
            entidad="limpiador",
            id_entidad="N/A",
            detalles=f"Error al detectar duplicados: {str(e)}",
            id_sesion=id_sesion,
            usuario=usuario
        )
        return {
            'error': str(e),
            'cantidad': 0,
            'porcentaje': 0,
            'grupos_duplicados': pd.DataFrame(),
            'indices': []
        }
