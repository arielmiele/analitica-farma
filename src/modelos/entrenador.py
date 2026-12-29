"""
Módulo para entrenar modelos de machine learning.
Implementa la funcionalidad de benchmarking de múltiples modelos.
"""
import pandas as pd
import numpy as np
import time
import scipy.sparse as sp
from datetime import datetime
from typing import Dict, List, Optional
from .modelo_serializer import huella_datos, serializar_modelos_benchmarking, deserializar_modelos_benchmarking
from src.audit.logger import log_audit
from src.config.ajustes import SEMILLA
from src.modelos import criterios
from src.modelos.preprocesamiento import detectar_tipo_problema, preparar_datos, preparar_datos_para_ml
from src.modelos.particion import PLIEGUES_CV
from src.modelos.reproducibilidad import ficha_de_entrenamiento
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    r2_score, mean_squared_error, mean_absolute_error
)
from src.database.modelos_db import (
    insertar_benchmarking_modelos,
    insertar_historial_ejecucion,
    obtener_ultimo_benchmarking as _obtener_ultimo_benchmarking,
    obtener_benchmarking_por_id as _obtener_benchmarking_db,
)

# Importar modelos de clasificación
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier, 
    AdaBoostClassifier
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

# Importar modelos de regresión
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor, 
    AdaBoostRegressor
)
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor

# Definición de modelos para clasificación y regresión
CLASSIFICATION_MODELS = {
    'LogisticRegression': LogisticRegression(max_iter=1000, random_state=SEMILLA),
    'DecisionTree': DecisionTreeClassifier(random_state=SEMILLA),
    'RandomForest': RandomForestClassifier(random_state=SEMILLA),
    'GradientBoosting': GradientBoostingClassifier(random_state=SEMILLA),
    'SVC': SVC(probability=True, random_state=SEMILLA),
    'KNeighbors': KNeighborsClassifier(),
    'GaussianNB': GaussianNB(),
    'AdaBoost': AdaBoostClassifier(random_state=SEMILLA)
}

REGRESSION_MODELS = {
    'LinearRegression': LinearRegression(),
    'Ridge': Ridge(random_state=SEMILLA),
    'Lasso': Lasso(random_state=SEMILLA),
    'ElasticNet': ElasticNet(random_state=SEMILLA),
    'DecisionTree': DecisionTreeRegressor(random_state=SEMILLA),
    'RandomForest': RandomForestRegressor(random_state=SEMILLA),
    'GradientBoosting': GradientBoostingRegressor(random_state=SEMILLA),
    'SVR': SVR(),
    'KNeighbors': KNeighborsRegressor(),
    'AdaBoost': AdaBoostRegressor(random_state=SEMILLA)
}


def entrenar_modelo(
    nombre_modelo: str, 
    modelo,
    X_train: np.ndarray, 
    y_train: np.ndarray, 
    X_test: np.ndarray, 
    y_test: np.ndarray,
    tipo_problema: str,
    id_sesion: str,
    usuario: str,
    metrica_cv: str = 'f1_macro'
) -> Dict:
    """
    Entrena un modelo específico y calcula sus métricas.
    
    Args:
        nombre_modelo (str): Nombre del modelo
        modelo: Instancia del modelo a entrenar
        X_train, y_train: Datos de entrenamiento
        X_test, y_test: Datos de prueba
        tipo_problema (str): 'clasificacion' o 'regresion'
        id_sesion (str): ID de sesión para trazabilidad
        usuario (str): Usuario que ejecuta la acción
        metrica_cv (str): Métrica principal de validación cruzada en clasificación (regresión usa R²)
        
    Returns:
        Dict: Diccionario con resultados del entrenamiento
    """
    resultado = {
        'nombre': nombre_modelo,
        'entrenado': False,
        'error': None,
        'tiempo_entrenamiento': 0,
        'metricas': {},
        'modelo_objeto': None  # Almacenaremos el modelo entrenado aquí
    }
    
    try:
        # Registrar tiempo de inicio
        tiempo_inicio = time.time()
        
        # Entrenar modelo
        modelo.fit(X_train, y_train)
        
        # Guardar el modelo entrenado
        resultado['modelo_objeto'] = modelo
        
        # Calcular tiempo de entrenamiento
        tiempo_fin = time.time()
        resultado['tiempo_entrenamiento'] = tiempo_fin - tiempo_inicio
        
        # Hacer predicciones
        y_pred = modelo.predict(X_test)
        
        # Calcular métricas según el tipo de problema
        if tipo_problema == 'clasificacion':
            # Macro: cada clase pesa lo mismo. Con promedio ponderado, recall siempre es igual a accuracy
            resultado['metricas'] = {
                'accuracy': accuracy_score(y_test, y_pred),
                'precision_macro': precision_score(y_test, y_pred, average='macro', zero_division=0),
                'recall_macro': recall_score(y_test, y_pred, average='macro', zero_division=0),
                'f1_macro': f1_score(y_test, y_pred, average='macro', zero_division=0)
            }
        else:  # regresión
            resultado['metricas'] = {
                'r2': r2_score(y_test, y_pred),
                'mse': mean_squared_error(y_test, y_pred),
                'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
                'mae': mean_absolute_error(y_test, y_pred)
            }
            metrica_cv = 'r2'
        
        # Todos los criterios salen de los mismos pliegues: calcularlos juntos no entrena de más
        resultado['puntajes_cv'] = criterios.puntajes_cv(
            cross_validate(modelo, X_train, y_train, cv=PLIEGUES_CV, scoring=criterios.scorers(tipo_problema)),
            tipo_problema,
        )
        resultado['metricas']['cv_score_media'] = resultado['puntajes_cv'][metrica_cv]['media']
        resultado['metricas']['cv_score_std'] = resultado['puntajes_cv'][metrica_cv]['std']
        
        resultado['entrenado'] = True
        log_audit(
            usuario=usuario,
            accion="ENTRENAMIENTO_EXITOSO",
            entidad="entrenador",
            id_entidad=nombre_modelo,
            detalles=f"Modelo {nombre_modelo} entrenado correctamente.",
            id_sesion=id_sesion
        )
        
    except Exception as e:
        resultado['error'] = str(e)
        log_audit(
            usuario=usuario,
            accion="ERROR_ENTRENAMIENTO",
            entidad="entrenador",
            id_entidad=nombre_modelo,
            detalles=f"Error al entrenar modelo {nombre_modelo}: {str(e)}",
            id_sesion=id_sesion
        )
    
    return resultado

def ejecutar_benchmarking(
    X: pd.DataFrame, 
    y: pd.Series, 
    id_sesion: str,
    usuario: str,
    tipo_problema: Optional[str] = None,
    test_size: float = 0.2,
    id_usuario: int = 1,
    db_path: Optional[str] = None,
    metrica_cv: str = 'f1_macro',
    predictoras: Optional[List[str]] = None,
    al_avanzar=None,
    huella_origen: Optional[str] = None,
    nombre_dataset: Optional[str] = None,
    fechas: Optional[Dict] = None,
    codificacion: Optional[List[Dict]] = None
) -> Dict:
    """
    Ejecuta un benchmarking de múltiples modelos de ML.
    
    Args:
        X (pd.DataFrame): Variables predictoras
        y (pd.Series): Variable objetivo
        id_sesion (str): ID de sesión para trazabilidad
        usuario (str): Usuario que ejecuta la acción
        tipo_problema (str, opcional): Si no se especifica, se detecta automáticamente
        test_size (float): Tamaño del conjunto de prueba
        id_usuario (int): ID del usuario que realiza la acción
        db_path (str, opcional): Ruta a la base de datos
        metrica_cv (str): Métrica con la que se ordena en clasificación (regresión usa R²)
        predictoras (list, opcional): Columnas elegidas por el usuario, antes de transformar fechas
        al_avanzar (callable, opcional): al_avanzar(hechos, total, texto) antes de cada modelo y al terminar
        huella_origen (str, opcional): huella de los datos antes de tratar las fechas; se guarda para reconocerlos
        nombre_dataset (str, opcional): archivo de donde salen los datos, para el historial
        fechas (dict, opcional): cómo se trataron las columnas de fecha, para la ficha de reproducibilidad
        codificacion (list, opcional): cómo se codifica cada predictora, para predecir con datos nuevos
        
    Returns:
        Dict: Resultados del benchmarking. Si no se pudo guardar no tiene 'id', y lo dice en 'avisos'
    """
    inicio = time.time()
    # Detectar tipo de problema si no se especificó
    if tipo_problema is None:
        tipo_problema = detectar_tipo_problema(y)
    
    log_audit(
        usuario=usuario,
        accion="INICIO_BENCHMARKING",
        entidad="entrenador",
        id_entidad="N/A",
        detalles=f"Iniciando benchmarking para problema de {tipo_problema}",
        id_sesion=id_sesion
    )
    
    # Orden fijo: los árboles sortean y desempatan columnas por posición, así que el orden en que
    # se eligieron las predictoras cambiaría las métricas
    X = X[sorted(X.columns, key=str)]

    # Preprocesar los datos para que sean compatibles con ML
    X_preprocesado = preparar_datos_para_ml(X, id_sesion, usuario)
    
    # Preparar datos
    X_train, X_test, y_train, y_test, le, avisos = preparar_datos(
        X_preprocesado, y, tipo_problema, test_size, id_sesion=id_sesion, usuario=usuario
    )
    
    # Seleccionar los modelos según el tipo de problema
    catalogo = CLASSIFICATION_MODELS if tipo_problema == 'clasificacion' else REGRESSION_MODELS
    # Copias nuevas en cada ejecución. Las medias que completan los faltantes y el escalador viajan
    # con el modelo: se ajustan solo con las filas de cada entrenamiento, también en cada pliegue.
    # keep_empty_features: una columna vacía en un pliegue se completa con 0 en lugar de desaparecer
    modelos = {
        nombre: Pipeline([
            ('imputacion', SimpleImputer(strategy='mean', keep_empty_features=True)),
            ('escalado', StandardScaler()),
            ('modelo', clone(estimador)),
        ])
        for nombre, estimador in catalogo.items()
    }
    if tipo_problema != 'clasificacion':
        metrica_cv = 'r2'
    
    # Resultados del benchmarking
    resultados = {
        'tipo_problema': tipo_problema,
        'modelos_exitosos': [],
        'modelos_fallidos': [],
        'mejor_modelo': None,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'total_modelos': len(modelos),
        'variable_objetivo': y.name,
        'id_dataset': huella_datos(X, y),
        'huella_origen': huella_origen,
        'nombre_dataset': nombre_dataset,
        'total_filas': len(X),
        'porcentaje_test': test_size * 100,
        # La validación cruzada usa los de entrenamiento; las visualizaciones, los de prueba
        'X_train': X_train,
        'y_train': y_train,
        'X_test': X_test,
        'y_test': y_test,
        # columnas_originales: selección del usuario antes de preprocesamiento (fechas, etc.)
        'columnas_originales': X.columns.tolist(),
        # columnas_entrenamiento: columnas POST-preprocesamiento (las que el modelo realmente ve)
        'columnas_entrenamiento': X_preprocesado.columns.tolist(),
        'codificacion': codificacion,
        'tiene_label_encoder': le is not None,
        'metrica_cv': metrica_cv,
        'ficha': ficha_de_entrenamiento(fechas),
        'avisos': avisos,
        'predictoras_seleccionadas': list(predictoras or X.columns)
    }
    
    # Guardar label encoder si existe
    if le is not None:
        resultados['clases'] = le.classes_.tolist()
    
    # Entrenar cada modelo y capturar errores individualmente
    for posicion, (nombre, modelo) in enumerate(modelos.items()):
        if al_avanzar:
            al_avanzar(posicion, len(modelos), f"Entrenando {posicion + 1} de {len(modelos)}: {nombre}")
        log_audit(
            usuario=usuario,
            accion="INICIO_ENTRENAMIENTO_MODELO",
            entidad="entrenador",
            id_entidad=nombre,
            detalles=f"Entrenando modelo: {nombre}",
            id_sesion=id_sesion
        )
        
        try:
            resultado = entrenar_modelo(
                nombre, modelo, X_train, y_train, X_test, y_test, tipo_problema, id_sesion, usuario, metrica_cv
            )
            
            resultado['posicion_catalogo'] = posicion  # desempata al ordenar
            # Agregar a lista de exitosos o fallidos
            if resultado['entrenado']:
                resultados['modelos_exitosos'].append(resultado)
            else:
                resultados['modelos_fallidos'].append(resultado)
                log_audit(
                    usuario=usuario,
                    accion="MODELO_FALLIDO",
                    entidad="entrenador",
                    id_entidad=nombre,
                    detalles=f"El modelo {nombre} no se pudo entrenar: {resultado['error']}",
                    id_sesion=id_sesion
                )
        except Exception as e:
            # Capturar cualquier error no manejado durante el entrenamiento
            error_msg = f"Error no manejado en modelo {nombre}: {str(e)}"
            log_audit(
                usuario=usuario,
                accion="ERROR_ENTRENAMIENTO_MODELO",
                entidad="entrenador",
                id_entidad=nombre,
                detalles=error_msg,
                id_sesion=id_sesion
            )
            resultados['modelos_fallidos'].append({
                'nombre': nombre,
                'entrenado': False,
                'error': error_msg,
                'tiempo_entrenamiento': 0,
                'metricas': {}
            })
    
    if al_avanzar:
        al_avanzar(len(modelos), len(modelos), "Ordenando resultados")

    _elegir_mejor(resultados)
    
    resultados['duracion_segundos'] = round(time.time() - inicio, 2)
    try:
        resultados['id'] = guardar_resultados_benchmarking(resultados, id_usuario, id_sesion, usuario, db_path)
    except Exception as e:
        # Ya quedó auditado. Entrenar pudo llevar minutos: los resultados sirven igual para esta sesión
        resultados['avisos'].append(
            "El entrenamiento no se pudo guardar: vale para esta sesión, pero al salir se pierde "
            f"y habrá que volver a entrenar. Detalle: {e}"
        )
    
    log_audit(
        usuario=usuario,
        accion="FIN_BENCHMARKING",
        entidad="entrenador",
        id_entidad="N/A",
        detalles=f"Benchmarking finalizado. Modelos exitosos: {len(resultados['modelos_exitosos'])}, fallidos: {len(resultados['modelos_fallidos'])}. "
                 f"Mejor modelo: {(resultados['mejor_modelo'] or {}).get('nombre', 'ninguno')}, "
                 f"por {criterios.nombre_de_la_regla(resultados)}",
        id_sesion=id_sesion
    )
    
    return resultados

def _elegir_mejor(resultados: Dict) -> None:
    """Ordena los modelos, anota con qué regla y elige el primero que tenga puntaje."""
    metrica = resultados['metrica_cv']
    ordenados = criterios.ordenar(resultados['modelos_exitosos'], metrica, resultados)
    sin_puntaje = [m['nombre'] for m in ordenados if criterios.puntaje(m, metrica, resultados) is None]
    mejor = ordenados[0] if len(sin_puntaje) < len(ordenados) else None
    
    resultados['modelos_exitosos'] = ordenados
    resultados['mejor_modelo'] = mejor
    resultados['regla_orden'] = criterios.regla_de_orden(metrica, mejor, resultados)
    if sin_puntaje:
        resultados['avisos'].append(
            f"Sin puntaje de validación cruzada: {', '.join(sin_puntaje)}. Falló al menos un pliegue; suele pasar "
            "cuando una clase tiene muy pocas filas. "
            + ("Quedan al final de la lista." if mejor else "No se puede proponer un mejor modelo.")
        )

def guardar_resultados_benchmarking(
    resultados: Dict, 
    id_usuario: int,
    id_sesion: str,
    usuario: str,
    db_path: Optional[str] = None
) -> int:
    """
    Guarda los resultados del benchmarking en el backend activo.
    
    Args:
        resultados (Dict): Resultados del benchmarking
        id_usuario (int): ID del usuario
        id_sesion (str): ID de sesión para trazabilidad
        usuario (str): Usuario que ejecuta la acción
        db_path (str, opcional): Ignorado, solo por compatibilidad
        
    Returns:
        int: ID del benchmarking guardado
    """
    benchmarking_id = 0
    
    # Crear una copia del diccionario para no modificar el original
    resultados_serializables = resultados.copy()
    
    # Convertir elementos no serializables a formatos serializables
    for clave in ('X_train', 'X_test', 'y_train', 'y_test'):
        if clave in resultados_serializables:
            datos = resultados_serializables[clave]
            if sp.issparse(datos):
                datos = datos.toarray()
            resultados_serializables[clave] = datos.tolist() if hasattr(datos, 'tolist') else None
    
    # Usar el serializador de modelos para manejar los objetos modelo
    resultados_serializables = serializar_modelos_benchmarking(resultados_serializables, id_sesion, usuario)
    
    try:
        benchmarking_id = insertar_benchmarking_modelos(resultados_serializables, id_usuario, id_sesion, usuario)
        # Registrar en historial de ejecuciones para el dashboard de auditoría
        try:
            insertar_historial_ejecucion(
                resultados=resultados,
                id_usuario=id_usuario,
                id_sesion=id_sesion,
                dataset_nombre=resultados.get("nombre_dataset") or "",
                duracion_segundos=resultados.get("duracion_segundos", 0.0),
            )
        except Exception as e:
            # El historial es secundario: el benchmarking ya se guardó y no debe fallar por esto
            log_audit(
                usuario=usuario,
                accion="ERROR_GUARDAR_HISTORIAL",
                entidad="entrenador",
                id_entidad=str(benchmarking_id),
                detalles=f"El benchmarking se guardó, pero no su historial: {e}",
                id_sesion=id_sesion
            )
        log_audit(
            usuario=usuario,
            accion="GUARDAR_BENCHMARKING",
            entidad="entrenador",
            id_entidad=str(benchmarking_id),
            detalles=f"Resultados de benchmarking guardados con ID {benchmarking_id}",
            id_sesion=id_sesion
        )
        return benchmarking_id
    except Exception as e:
        log_audit(
            usuario=usuario,
            accion="ERROR_GUARDAR_BENCHMARKING",
            entidad="entrenador",
            id_entidad="N/A",
            detalles=f"Error al guardar resultados de benchmarking en backend activo: {str(e)}",
            id_sesion=id_sesion
        )
        raise

def obtener_ultimo_benchmarking(
    id_usuario: Optional[int] = None,
    db_path: Optional[str] = None
) -> Optional[Dict]:
    """
    Obtiene los resultados del último benchmarking realizado.

    Args:
        id_usuario (int, opcional): ID del usuario para filtrar
        db_path (str, opcional): Ignorado, mantenido por compatibilidad
    """
    return _obtener_ultimo_benchmarking(id_usuario=id_usuario)

def obtener_benchmarking_por_id(
    benchmarking_id: int,
    db_path: Optional[str] = None,
    deserializar: bool = True,
    *,
    id_sesion: str,
    usuario: str
) -> Optional[Dict]:
    """
    Obtiene los resultados de un benchmarking específico por su ID.

    Args:
        benchmarking_id (int): ID del benchmarking a obtener
        db_path (str, opcional): Ignorado, mantenido por compatibilidad
        deserializar (bool): Si True, deserializa los objetos modelo
        id_sesion (str): ID de sesión para trazabilidad
        usuario (str): Usuario que ejecuta la acción
    """
    resultados = _obtener_benchmarking_db(benchmarking_id)
    if resultados is None:
        return None
    if deserializar:
        resultados = deserializar_modelos_benchmarking(resultados, id_sesion=id_sesion, usuario=usuario)
        log_audit(
            usuario=usuario,
            accion="DESERIALIZAR_MODELOS",
            entidad="entrenador",
            id_entidad=str(benchmarking_id),
            detalles=f"Modelos deserializados para benchmarking ID {benchmarking_id}",
            id_sesion=id_sesion,
        )
    return resultados
