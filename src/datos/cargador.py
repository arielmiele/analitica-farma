"""
Módulo para la carga de datos desde diferentes fuentes.
Proporciona funciones para cargar datos desde archivos CSV y almacenarlos en SQLite.
"""
import io
import os
import pandas as pd
from datetime import datetime
from typing import Optional
from src.config.fechas import ahora_utc
from src.audit.logger import log_audit
from src.errores import ErrorDeOperacion

def _detectar_encoding(archivo) -> str:
    """
    Devuelve 'utf-8' si el archivo se puede leer así y 'latin-1' si no.

    Latin-1 es lo que exporta Excel en Windows en español y acepta cualquier byte,
    así que alcanza con esta prueba sin adivinar la codificación.
    """
    contenido = archivo.read()
    archivo.seek(0)
    if isinstance(contenido, str):  # abierto en modo texto: ya está decodificado
        return 'utf-8'
    try:
        contenido.decode('utf-8')
    except UnicodeDecodeError:
        return 'latin-1'
    return 'utf-8'

def cargar_datos_desde_csv(archivo, id_sesion: str, usuario, **kwargs):
    nombre_archivo = "N/A"
    try:
        # Determinar el nombre del archivo
        if hasattr(archivo, 'name'):
            nombre_archivo = archivo.name
        else:
            nombre_archivo = os.path.basename(archivo)

        # Auto-detectar encoding si no se especificó
        if 'encoding' not in kwargs and hasattr(archivo, 'read'):
            encoding_detectado = _detectar_encoding(archivo)
            kwargs['encoding'] = encoding_detectado
        
        # Cargar el archivo
        df = pd.read_csv(archivo, **kwargs)
        
        # Validar que el DataFrame no esté vacío
        if df.empty:
            log_audit(
                usuario=usuario,
                accion="CARGA_CSV_VACIO",
                entidad="cargador",
                id_entidad=nombre_archivo,
                detalles=f"El archivo {nombre_archivo} está vacío o no contiene datos válidos",
                id_sesion=id_sesion
            )
            return df, {"error": "El archivo está vacío", "nombre_archivo": nombre_archivo, "origen": "csv"}
        
        # Metadatos básicos
        metadatos = {
            'nombre_archivo': nombre_archivo,
            'fecha_carga': ahora_utc(),
            'filas': df.shape[0],
            'columnas': df.shape[1],
            'columnas_nombres': list(df.columns),
            'tipos_datos': {col: str(df[col].dtype) for col in df.columns},
            'origen': 'csv'
        }
        
        log_audit(
            usuario=usuario,
            accion="CARGA_CSV_EXITOSA",
            entidad="cargador",
            id_entidad=nombre_archivo,
            detalles=f"Archivo CSV cargado exitosamente: {nombre_archivo}, {df.shape[0]} filas, {df.shape[1]} columnas",
            id_sesion=id_sesion
        )
        
        return df, metadatos
    
    except Exception as e:
        error_msg = f"Error al cargar el archivo CSV: {str(e)}"
        log_audit(
            usuario=usuario,
            accion="ERROR_CARGA_CSV",
            entidad="cargador",
            id_entidad=nombre_archivo,
            detalles=error_msg,
            id_sesion=id_sesion
        )
        raise Exception(error_msg)

def validar_dataframe_csv(df, id_sesion: str, usuario):
    """
    Realiza validaciones básicas sobre un DataFrame cargado desde CSV.
    Args:
        df (pd.DataFrame): DataFrame a validar
    Returns:
        list: Lista de advertencias encontradas
        dict: Metadatos de validación
    """
    warnings = []
    if df.empty:
        warnings.append("El DataFrame está vacío.")
        log_audit(
            usuario=usuario,
            accion="VALIDACION_CSV_VACIO",
            entidad="cargador",
            id_entidad="N/A",
            detalles="El DataFrame está vacío.",
            id_sesion=id_sesion
        )
        return warnings, {}
    # Verificar filas completamente vacías
    filas_vacias = df.isna().all(axis=1).sum()
    if filas_vacias > 0:
        warning_msg = f"El archivo contiene {filas_vacias} filas completamente vacías"
        warnings.append(warning_msg)
        log_audit(
            usuario=usuario,
            accion="VALIDACION_FILAS_VACIAS",
            entidad="cargador",
            id_entidad="N/A",
            detalles=warning_msg,
            id_sesion=id_sesion
        )
    # Verificar columnas con valores faltantes
    columnas_con_nulos = {col: df[col].isna().sum() for col in df.columns if df[col].isna().any()}
    if columnas_con_nulos:
        detalle = ", ".join(f"{columna} ({nulos})" for columna, nulos in columnas_con_nulos.items())
        warning_msg = f"Columnas con valores faltantes: {detalle}"
        warnings.append(warning_msg)
        log_audit(
            usuario=usuario,
            accion="VALIDACION_COLUMNAS_NULOS",
            entidad="cargador",
            id_entidad="N/A",
            detalles=warning_msg,
            id_sesion=id_sesion
        )
    # Verificar duplicados
    duplicados = df.duplicated().sum()
    if duplicados > 0:
        warning_msg = f"Se detectaron {duplicados} filas duplicadas"
        warnings.append(warning_msg)
        log_audit(
            usuario=usuario,
            accion="VALIDACION_DUPLICADOS",
            entidad="cargador",
            id_entidad="N/A",
            detalles=warning_msg,
            id_sesion=id_sesion
        )
    # Tipos de datos
    tipos_inferidos = {col: str(df[col].dtype) for col in df.columns}
    log_audit(
        usuario=usuario,
        accion="VALIDACION_TIPOS_DATOS",
        entidad="cargador",
        id_entidad="N/A",
        detalles=f"Tipos de datos inferidos: {tipos_inferidos}",
        id_sesion=id_sesion
    )
    metadatos_validacion = {
        'filas_vacias': filas_vacias,
        'columnas_con_nulos': columnas_con_nulos,
        'duplicados': duplicados,
        'tipos_datos': tipos_inferidos
    }
    return warnings, metadatos_validacion


def cargar_datos_entrada(
    df: Optional[pd.DataFrame], columna_objetivo: Optional[str] = None, *, id_sesion: str, usuario
):
    """
    Separa el dataset activo en (X, y) para la explicación de modelos.
    Args:
        df (pd.DataFrame): Dataset activo; None si no hay ninguno cargado
        columna_objetivo (str): Nombre de la variable objetivo (si no se especifica, se intenta inferir)
    Returns:
        X (pd.DataFrame): Variables predictoras
        y (pd.Series): Variable objetivo
    """
    try:
        if df is None or df.empty:
            raise ValueError("No hay dataset cargado o está vacío.")
        # Inferir columna objetivo si no se especifica
        if not columna_objetivo:
            posibles_objetivo = [col for col in df.columns if col.lower() in ['target', 'objetivo', 'y', 'clase']]
            if posibles_objetivo:
                columna_objetivo = posibles_objetivo[0]
            else:
                raise ValueError("No se pudo inferir la columna objetivo. Especifíquela explícitamente.")
        if columna_objetivo not in df.columns:
            raise ValueError(f"La columna objetivo '{columna_objetivo}' no existe en el dataset.")
        X = df.drop(columns=[columna_objetivo])
        y = df[columna_objetivo]
        return X, y
    except Exception as e:
        log_audit(
            usuario=usuario,
            accion="ERROR_CARGA_DATOS_ENTRADA",
            entidad="cargador",
            id_entidad=columna_objetivo if columna_objetivo else 'N/A',
            detalles=f"Error en cargar_datos_entrada: {str(e)}",
            id_sesion=id_sesion
        )
        raise ErrorDeOperacion(f"No se pudieron cargar los datos de entrada: {e}") from e
