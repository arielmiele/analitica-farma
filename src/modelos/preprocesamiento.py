"""
Preparación de datos para entrenar y explicar modelos: tipo de problema, partición y codificación.
"""
import pandas as pd
import numpy as np
from typing import List, Tuple, Optional
from src.audit.logger import log_audit
from src.config.ajustes import SEMILLA
from src.modelos.particion import aviso_pocas_muestras, revisar_estratificacion
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Qué hacer con las columnas de fecha; el texto es el que ve el usuario
FECHAS_CONVERTIR = "Convertir automáticamente"
FECHAS_ELIMINAR = "Eliminar columnas de fecha"
FECHAS_MANTENER = "Mantener como están (podría causar errores)"

_PATRON_FECHA = r"\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{4}|\d{1,2}[-/]\d{1,2}[-/]\d{2}"


def detectar_columnas_fecha(X: pd.DataFrame) -> List[str]:
    """Columnas de fecha, ya sea por tipo o porque sus primeros textos lo parecen."""
    columnas = []
    for columna in X.columns:
        if X[columna].dtype == "datetime64[ns]":
            columnas.append(columna)
        elif X[columna].dtype == "object":
            if any(X[columna].dropna().astype(str).iloc[:5].str.match(_PATRON_FECHA)):
                columnas.append(columna)
    return columnas


def tratar_fechas(X: pd.DataFrame, columnas: List[str], opcion: str) -> Tuple[pd.DataFrame, dict]:
    """
    Aplica la opción elegida sobre las columnas de fecha.

    Returns:
        Tuple: el DataFrame resultante y {'convertidas', 'eliminadas', 'errores': {columna: motivo}}
    """
    hecho = {"convertidas": [], "eliminadas": [], "errores": {}}
    if not columnas or opcion == FECHAS_MANTENER:
        return X, hecho
    if opcion == FECHAS_ELIMINAR:
        hecho["eliminadas"] = list(columnas)
        return X.drop(columns=columnas), hecho

    X = X.copy()
    for columna in columnas:
        try:
            fechas = X[columna]
            if fechas.dtype != "datetime64[ns]":
                fechas = pd.to_datetime(fechas, errors="coerce")
            X[f"{columna}_año"] = fechas.dt.year
            X[f"{columna}_mes"] = fechas.dt.month
            X[f"{columna}_dia"] = fechas.dt.day
            X = X.drop(columns=[columna])
            hecho["convertidas"].append(columna)
        except Exception as e:
            # La columna queda como estaba y la página avisa cuál fue y por qué
            hecho["errores"][columna] = str(e)
    return X, hecho


def detectar_tipo_problema(y: pd.Series) -> str:
    """
    Detecta automáticamente si se trata de un problema de clasificación o regresión
    
    Args:
        y (pd.Series): Variable objetivo
        
    Returns:
        str: 'clasificacion' o 'regresion'
    """
    # Si la variable objetivo es categórica o tiene pocos valores únicos, asumimos clasificación
    if y.dtype == 'object' or y.dtype == 'category' or y.dtype == 'bool':
        return 'clasificacion'
    
    # Si tiene pocos valores únicos en relación al total de muestras, probablemente es clasificación
    unique_ratio = len(y.unique()) / len(y)
    if unique_ratio < 0.05 or len(y.unique()) < 10:
        return 'clasificacion'
    
    # En caso contrario, asumimos regresión
    return 'regresion'


def preparar_datos(
    X: pd.DataFrame, 
    y: pd.Series, 
    tipo_problema: str,
    test_size: float = 0.2,
    id_sesion: str = "sin_sesion",
    usuario: str = "sistema"
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[LabelEncoder], List[str]]:
    """
    Divide en train/test (estratificado en clasificación, si las clases lo permiten)
    y codifica las etiquetas. No escala: el escalado va dentro de cada modelo, para que
    se ajuste solo con los datos con que ese modelo entrena.
    
    Args:
        X (pd.DataFrame): Variables predictoras
        y (pd.Series): Variable objetivo
        tipo_problema (str): 'clasificacion' o 'regresion'
        test_size (float): Tamaño del conjunto de prueba (por defecto 0.2)
        id_sesion (str): ID de sesión para trazabilidad
        usuario (str): Usuario que ejecuta la acción
        
    Returns:
        Tuple: X_train, X_test, y_train, y_test, le (LabelEncoder si es clasificación), avisos
    """
    # Reemplazar valores infinitos por NaN para evitar errores en sklearn
    X = X.replace([np.inf, -np.inf], np.nan)
    
    # Eliminar columnas completamente NaN (no aportan información)
    cols_all_nan = X.columns[X.isnull().all()].tolist()
    if cols_all_nan:
        X = X.drop(columns=cols_all_nan)
        log_audit(
            usuario=usuario,
            accion="COLUMNAS_ALL_NAN_ELIMINADAS",
            entidad="entrenador",
            id_entidad="preparar_datos",
            detalles=f"Columnas eliminadas por ser completamente NaN: {cols_all_nan}",
            id_sesion=id_sesion
        )

    # Dividir datos en entrenamiento y prueba
    estratificar, avisos = False, []
    if tipo_problema == 'clasificacion':
        estratificar, avisos = revisar_estratificacion(y, test_size)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=SEMILLA, stratify=y if estratificar else None
    )
    if tipo_problema == 'clasificacion':
        avisos += aviso_pocas_muestras(y, y_train)
    for aviso in avisos:
        log_audit(
            usuario=usuario,
            accion="WARNING_CLASES_POCAS_MUESTRAS",
            entidad="entrenador",
            id_entidad="preparar_datos",
            detalles=aviso,
            id_sesion=id_sesion
        )
    X_train = X_train.to_numpy(dtype=float)
    X_test = X_test.to_numpy(dtype=float)
    
    # Para clasificación, codificar etiquetas si no son numéricas
    le = None
    if tipo_problema == 'clasificacion' and (y.dtype == 'object' or y.dtype == 'category'):
        le = LabelEncoder()
        le.fit(y)  # con todas las filas: sin estratificar, una clase puede quedar solo en test
        y_train = le.transform(y_train)
        y_test = le.transform(y_test)
    
    # Asegurar que sean arrays de numpy sin importar el caso previo
    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)
    
    return X_train, X_test, y_train, y_test, le, avisos


def preparar_datos_para_ml(X: pd.DataFrame, id_sesion: str, usuario: str) -> pd.DataFrame:
    """
    Preprocesa el DataFrame para hacerlo compatible con los algoritmos de ML y SHAP,
    detectando y transformando columnas de fecha, texto y categóricas.
    Asegura que el resultado final sea completamente numérico.
    
    Args:
        X (pd.DataFrame): DataFrame con variables predictoras
        id_sesion (str): ID de sesión para trazabilidad
        usuario (str): Usuario que ejecuta la acción
        
    Returns:
        pd.DataFrame: DataFrame preprocesado listo para ML y SHAP
    """
    X_preprocesado = X.copy()

    # Identificar columnas de fecha y convertirlas a características numéricas
    for columna in X_preprocesado.columns:
        # Detectar columnas de tipo datetime
        if pd.api.types.is_datetime64_any_dtype(X_preprocesado[columna]):
            log_audit(
                usuario=usuario,
                accion="PROCESAR_DATETIME",
                entidad="entrenador",
                id_entidad=columna,
                detalles=f"Procesando columna datetime: {columna}",
                id_sesion=id_sesion
            )
            
            # Extraer componentes útiles de la fecha
            X_preprocesado[f"{columna}_año"] = X_preprocesado[columna].dt.year
            X_preprocesado[f"{columna}_mes"] = X_preprocesado[columna].dt.month
            X_preprocesado[f"{columna}_dia"] = X_preprocesado[columna].dt.day
            
            # Eliminar columna original de datetime
            X_preprocesado = X_preprocesado.drop(columns=[columna])
            
        # Intentar convertir columnas de texto con formato de fecha
        elif X_preprocesado[columna].dtype == 'object':
            # Comprobar si parece una fecha
            try:
                # Intentar parsear como fecha una muestra de valores
                muestra = X_preprocesado[columna].dropna().head(5)
                fechas_validas = True
                
                for valor in muestra:
                    try:
                        pd.to_datetime(valor)
                    except (ValueError, TypeError, OverflowError):
                        # Detección: un valor que no es fecha descarta la columna
                        fechas_validas = False
                        break
                
                if fechas_validas:
                    log_audit(
                        usuario=usuario,
                        accion="CONVERTIR_FECHA",
                        entidad="entrenador",
                        id_entidad=columna,
                        detalles=f"Convirtiendo columna con formato de fecha: {columna}",
                        id_sesion=id_sesion
                    )
                    # Convertir a datetime y extraer componentes
                    fechas = pd.to_datetime(X_preprocesado[columna], errors='coerce')
                    
                    # Solo procesar si se pudieron convertir la mayoría de los valores
                    if fechas.isna().mean() < 0.3:  # Si menos del 30% son NaN
                        X_preprocesado[f"{columna}_año"] = fechas.dt.year
                        X_preprocesado[f"{columna}_mes"] = fechas.dt.month
                        X_preprocesado[f"{columna}_dia"] = fechas.dt.day
                        
                        # Eliminar columna original
                        X_preprocesado = X_preprocesado.drop(columns=[columna])
            except Exception as e:
                log_audit(
                    usuario=usuario,
                    accion="WARNING_CONVERTIR_FECHA",
                    entidad="entrenador",
                    id_entidad=columna,
                    detalles=f"No se pudo convertir la columna {columna} a fecha: {str(e)}",
                    id_sesion=id_sesion
                )
    
    # Convertir columnas categóricas (object/category) a numéricas usando one-hot encoding
    columnas_objeto = X_preprocesado.select_dtypes(include=['object', 'category']).columns
    
    for columna in columnas_objeto:
        log_audit(
            usuario=usuario,
            accion="ONE_HOT_ENCODING",
            entidad="entrenador",
            id_entidad=columna,
            detalles=f"Aplicando one-hot encoding a columna categórica: {columna}",
            id_sesion=id_sesion
        )
        # Limitar cardinalidad a 10 categorías más frecuentes
        if X_preprocesado[columna].nunique() > 10:
            top_categorias = X_preprocesado[columna].value_counts().nlargest(10).index
            X_preprocesado[columna] = X_preprocesado[columna].apply(
                lambda x, top=top_categorias: x if x in top else 'OTROS'
            )
        
        # Aplicar one-hot encoding
        dummies = pd.get_dummies(
            X_preprocesado[columna], 
            prefix=columna, 
            drop_first=True,  # Evitar multicolinealidad
            dummy_na=True,  # Considerar NaN como categoría
            dtype=int  # por defecto son bool y el filtro de no numéricas las descartaría
        )
        
        # Unir los dummies al DataFrame
        X_preprocesado = pd.concat([X_preprocesado, dummies], axis=1)
        
        # Eliminar columna original
        X_preprocesado = X_preprocesado.drop(columns=[columna])
    
    # Las booleanas (sí/no) no cuentan como numéricas para el filtro siguiente
    for columna in X_preprocesado.columns:
        if pd.api.types.is_bool_dtype(X_preprocesado[columna]):
            X_preprocesado[columna] = X_preprocesado[columna].astype(float)

    # Eliminar columnas que no sean numéricas (por seguridad)
    columnas_no_numericas = X_preprocesado.select_dtypes(exclude=[np.number]).columns
    if len(columnas_no_numericas) > 0:
        log_audit(
            usuario=usuario,
            accion="WARNING_COLUMNAS_NO_NUMERICAS",
            entidad="entrenador",
            id_entidad="N/A",
            detalles=f"Eliminando columnas no numéricas no convertidas: {list(columnas_no_numericas)}",
            id_sesion=id_sesion
        )
        X_preprocesado = X_preprocesado.drop(columns=columnas_no_numericas)

    # Manejar valores faltantes (NaN)
    X_preprocesado = X_preprocesado.fillna(X_preprocesado.mean(numeric_only=True))
    X_preprocesado = X_preprocesado.fillna(0)

    return X_preprocesado
