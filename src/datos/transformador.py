"""
Módulo para la transformación de datos.

Este módulo contiene funciones para realizar transformaciones en DataFrames,
especialmente para corregir problemas detectados durante la validación:
- Corrección de tipos de datos
- Extracción de variables a partir de fechas
"""

import pandas as pd
import numpy as np
from src.audit.logger import log_audit

# Opciones que ofrece validar_tipos_datos y el tipo al que convierte cada una.
# Las que empiezan con "Mantener" no figuran: no hacen nada.
TIPO_POR_OPCION = {
    'Convertir a categórica': 'category',
    'Convertir a numérico': 'float',
    'Convertir a fecha': 'datetime',
}

# Día/mes antes que mes/día porque es la convención local; gana el primero que lee todos los valores
FORMATOS_FECHA = (
    '%Y-%m-%d', '%Y/%m/%d', '%Y.%m.%d', '%Y-%m-%d %H:%M:%S',
    '%d/%m/%Y', '%d-%m-%Y', '%d.%m.%Y', '%d/%m/%Y %H:%M:%S', '%d/%m/%y',
    '%m/%d/%Y', '%m-%d-%Y',
    '%d %b %Y', '%d %B %Y', '%b %d %Y', '%B %d %Y',
)


def _a_bool(val):
    """Interpreta textos como sí/no; lo que no reconoce queda nulo."""
    if pd.isna(val):
        return np.nan
    val_str = str(val).lower().strip()
    if val_str in ('true', 'yes', 'si', 'verdadero', 'y', 's', 't', '1'):
        return True
    if val_str in ('false', 'no', 'falso', 'n', 'f', '0'):
        return False
    return np.nan


def _a_fecha(serie):
    """Convierte a datetime sin dejar vacíos los valores que no entiende."""
    if pd.api.types.is_datetime64_any_dtype(serie):
        return serie
    for formato in FORMATOS_FECHA:
        fechas = pd.to_datetime(serie, format=formato, errors='coerce')
        if fechas.notna().sum() == serie.notna().sum():
            return fechas
    raise ValueError("Ningún formato de fecha reconoce todos los valores; la columna no se modificó")


def corregir_tipo_datos(df, columna, tipo_destino, id_sesion, usuario, metodo='auto'):
    """
    Corrige el tipo de datos de una columna.
    
    Args:
        df (pd.DataFrame): DataFrame a transformar
        columna (str): Nombre de la columna a transformar
        tipo_destino (str): Tipo de dato destino ('int', 'float', 'str', 'bool', 'datetime', 'category')
        id_sesion (str): ID de sesión para trazabilidad
        usuario (str): Usuario que ejecuta la acción
        metodo (str): Método de conversión ('auto', 'forzar', 'inferir')
        
    Returns:
        pd.DataFrame: DataFrame con la columna transformada
    
    Raises:
        ValueError: Si el tipo de dato no es válido o la columna no existe
    """
    if columna not in df.columns:
        raise ValueError(f"La columna {columna} no existe en el DataFrame")
    
    df_result = df.copy()
    
    log_audit(
        usuario=usuario,
        accion="INICIO_TRANSFORMACION",
        entidad="transformador",
        id_entidad=columna,
        detalles=f"Iniciando corrección de tipo de dato en columna {columna} a {tipo_destino}",
        id_sesion=id_sesion
    )
    
    try:
        # Conversión según el tipo destino
        if tipo_destino == 'int':
            if metodo == 'forzar':
                # Eliminar caracteres no numéricos y convertir
                df_result[columna] = df_result[columna].astype(str).str.extract(r'(\d+)').astype(float).astype('Int64')
            else:
                # Usar tipo Int64 de pandas que permite NaN
                df_result[columna] = pd.to_numeric(df_result[columna], errors='coerce').astype('Int64')
                
        elif tipo_destino == 'float':
            if metodo == 'forzar':
                # Extraer números, incluyendo decimales
                df_result[columna] = df_result[columna].astype(str).str.extract(r'([-+]?\d*\.\d+|\d+)')[0].astype(float)
            else:
                df_result[columna] = pd.to_numeric(df_result[columna], errors='coerce')
                
        elif tipo_destino == 'str':
            df_result[columna] = df_result[columna].astype(str)
            
        elif tipo_destino == 'bool':
            if metodo == 'inferir':
                # Intentar inferir valores booleanos de manera más inteligente
                df_result[columna] = df_result[columna].apply(_a_bool)
            else:
                # Método estándar
                df_result[columna] = df_result[columna].astype(bool)
                
        elif tipo_destino == 'datetime':
            df_result[columna] = _a_fecha(df_result[columna])

        elif tipo_destino == 'category':
            df_result[columna] = df_result[columna].astype('category')

        else:
            raise ValueError(f"Tipo de dato {tipo_destino} no soportado")
            
        log_audit(
            usuario=usuario,
            accion="TRANSFORMACION_EXITOSA",
            entidad="transformador",
            id_entidad=columna,
            detalles=f"Corrección de tipo exitosa para columna {columna} a {tipo_destino}",
            id_sesion=id_sesion
        )
        
    except Exception as e:
        log_audit(
            usuario=usuario,
            accion="ERROR_TRANSFORMACION",
            entidad="transformador",
            id_entidad=columna,
            detalles=f"Error al corregir tipo de dato en columna {columna}: {str(e)}",
            id_sesion=id_sesion
        )
        raise
        
    return df_result


def extraer_variables_fecha(df, columna, id_sesion, usuario, variables=None):
    """
    Extrae variables derivadas de una columna de fecha: año, mes, día, día_semana, día_año, semana, etc.
    Args:
        df (pd.DataFrame): DataFrame de entrada
        columna (str): Nombre de la columna de fecha
        id_sesion (str): ID de sesión para trazabilidad
        usuario (str): Usuario que ejecuta la acción
        variables (list, opcional): Lista de variables a extraer. Si None, extrae todas.
    Returns:
        pd.DataFrame: DataFrame con nuevas columnas agregadas
    """
    if columna not in df.columns:
        raise ValueError(f"La columna {columna} no existe en el DataFrame")
    df_result = df.copy()
    fechas = pd.to_datetime(df_result[columna], errors='coerce')
    todas = {
        'anio': fechas.dt.year,
        'mes': fechas.dt.month,
        'dia': fechas.dt.day,
        'dia_semana': fechas.dt.weekday,
        'nombre_dia': fechas.dt.day_name(),
        'nombre_mes': fechas.dt.month_name(),
        'dia_anio': fechas.dt.dayofyear,
        'semana': fechas.dt.isocalendar().week,
        'es_fin_de_semana': fechas.dt.weekday >= 5,
        'fecha_epoch': fechas.astype('int64') // 10**9
    }
    if variables is None:
        variables = list(todas.keys())
    for var in variables:
        if var in todas:
            df_result[f"{columna}_{var}"] = todas[var]
    log_audit(
        usuario=usuario,
        accion="EXTRACCION_FECHA",
        entidad="transformador",
        id_entidad=columna,
        detalles=f"Extraídas variables {variables} de la columna {columna}",
        id_sesion=id_sesion
    )
    return df_result
