"""
Módulo para la evaluación detallada de modelos de machine learning.
"""
import os
import sqlite3
from typing import Dict, Optional
import numpy as np
import pandas as pd
from src.audit.logger import log_audit

def obtener_ultimos_benchmarkings(
    limite: int,
    id_usuario: Optional[int],
    id_sesion: str,
    usuario: str,
    db_path: Optional[str] = None
) -> list:
    """
    Obtiene los últimos benchmarkings ejecutados.
    
    Args:
        limite: Número máximo de resultados a devolver
        id_usuario: ID del usuario para filtrar
        id_sesion (str): ID de sesión para trazabilidad
        usuario (str): Usuario que ejecuta la acción
        db_path: Ruta a la base de datos
        
    Returns:
        list: Lista de benchmarkings
    """
    conn = None
    try:
        # Determinar la ruta de la base de datos
        if db_path is None:
            db_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'analitica_farma.db')
        
        # Conectar a la base de datos
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        # Construir la consulta
        query = """
            SELECT id, tipo_problema, variable_objetivo, 
                   cantidad_modelos_exitosos, cantidad_modelos_fallidos, 
                   mejor_modelo, fecha_ejecucion 
            FROM benchmarking_modelos 
            WHERE 1=1
        """
        params = []
        
        if id_usuario:
            query += " AND id_usuario = ?"
            params.append(id_usuario)
        
        query += " ORDER BY fecha_ejecucion DESC LIMIT ?"
        params.append(limite)
        
        # Ejecutar la consulta
        cursor.execute(query, params)
        
        # Obtener y devolver resultados
        resultados = []
        for row in cursor.fetchall():
            resultados.append({
                "id": row['id'],
                "tipo_problema": row['tipo_problema'],
                "variable_objetivo": row['variable_objetivo'],
                "modelos_exitosos": row['cantidad_modelos_exitosos'],
                "modelos_fallidos": row['cantidad_modelos_fallidos'],
                "mejor_modelo": row['mejor_modelo'],
                "fecha": row['fecha_ejecucion']
            })
            
        return resultados
    
    except Exception as e:
        log_audit(
            usuario=usuario,
            accion="ERROR_OBTENER_BENCHMARKINGS",
            entidad="evaluador",
            id_entidad="N/A",
            detalles=f"Error al obtener últimos benchmarkings: {str(e)}",
            id_sesion=id_sesion
        )
        return []
    finally:
        if conn:
            conn.close()

def diagnosticar_visualizaciones(resultados_benchmarking: Dict, modelo: Dict) -> Dict:
    """
    Diagnostica si se cumplen los requisitos para generar visualizaciones avanzadas
    y proporciona recomendaciones si hay problemas.
    
    Args:
        resultados_benchmarking: Resultados completos del benchmarking
        modelo: Diccionario con información del modelo seleccionado
        
    Returns:
        Dict: Diccionario con estado de cada requisito y recomendaciones
    """
    diagnostico = {
        "requisitos": {},
        "recomendaciones": [],
        "puede_visualizar": True
    }
    
    # Verificar disponibilidad de datos de prueba
    if 'X_test' not in resultados_benchmarking or 'y_test' not in resultados_benchmarking:
        diagnostico["requisitos"]["datos_prueba"] = False
        diagnostico["recomendaciones"].append(
            "No se encontraron datos de prueba (X_test, y_test). Ejecute un nuevo benchmarking para generar visualizaciones avanzadas."
        )
        diagnostico["puede_visualizar"] = False
    else:
        diagnostico["requisitos"]["datos_prueba"] = True
    
    # Verificar disponibilidad del objeto modelo
    if 'modelo_objeto' not in modelo:
        diagnostico["requisitos"]["modelo_objeto"] = False
        diagnostico["recomendaciones"].append(
            "El objeto del modelo no está disponible. Esto puede ocurrir cuando los modelos no se deserializan correctamente. "
            "Si ha cargado datos nuevos, ejecute un nuevo benchmarking para garantizar que los modelos estén disponibles."
        )
        diagnostico["puede_visualizar"] = False
    else:
        diagnostico["requisitos"]["modelo_objeto"] = True
    
    # Verificar que el modelo sea compatible con predict_proba (para clasificación)
    if resultados_benchmarking.get('tipo_problema') == 'clasificacion' and diagnostico["requisitos"].get("modelo_objeto", False):
        try:
            # Comprobar si el modelo tiene el método predict_proba
            if hasattr(modelo['modelo_objeto'], 'predict_proba'):
                diagnostico["requisitos"]["predict_proba"] = True
            else:
                diagnostico["requisitos"]["predict_proba"] = False
                diagnostico["recomendaciones"].append(
                    f"El modelo {modelo['nombre']} no admite el cálculo de probabilidades (predict_proba). "
                    "Algunas visualizaciones como curvas ROC pueden no estar disponibles o ser limitadas."
                )
        except Exception as e:
            diagnostico["requisitos"]["predict_proba"] = False
            diagnostico["recomendaciones"].append(
                f"Error al verificar compatibilidad con predict_proba: {str(e)}"
            )
    
    # Verificar que haya suficientes métricas calculadas
    if not modelo.get('metricas'):
        diagnostico["requisitos"]["metricas"] = False
        diagnostico["recomendaciones"].append(
            "No se encontraron métricas para el modelo. Algunas visualizaciones pueden no estar disponibles."
        )
    else:
        diagnostico["requisitos"]["metricas"] = True
    
    # Verificar tipo de problema compatible
    if resultados_benchmarking.get('tipo_problema') not in ['clasificacion', 'regresion']:
        diagnostico["requisitos"]["tipo_problema"] = False
        diagnostico["recomendaciones"].append(
            f"El tipo de problema '{resultados_benchmarking.get('tipo_problema')}' no es compatible con las visualizaciones avanzadas disponibles."
        )
        diagnostico["puede_visualizar"] = False
    else:
        diagnostico["requisitos"]["tipo_problema"] = True
    
    return diagnostico

def comparar_metricas_regresion(modelos_dict, X_test, y_test):
    """
    Compara métricas de regresión para múltiples modelos.
    
    Args:
        modelos_dict: Diccionario con nombre -> {'modelo': modelo_objeto}
        X_test: Datos de prueba
        y_test: Etiquetas verdaderas de prueba
        
    Returns:
        pd.DataFrame: DataFrame con métricas comparativas
    """
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
    
    try:
        # Crear DataFrame para comparar métricas de los modelos
        metricas_comp = pd.DataFrame()
        
        for nombre, info in modelos_dict.items():
            y_pred = info['modelo'].predict(X_test)
            
            r2 = r2_score(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_test, y_pred)
            
            # Añadir métricas al DataFrame de comparación
            metricas_comp[nombre] = [r2, mse, rmse, mae]
        
        # Establecer nombres de filas para las métricas
        metricas_comp.index = pd.Index(['R²', 'MSE', 'RMSE', 'MAE'])
        
        return metricas_comp
        
    except Exception as e:
        log_audit(
            usuario="sistema",
            accion="ERROR_COMPARAR_METRICAS_REGRESION",
            entidad="evaluador",
            id_entidad="N/A",
            detalles=f"Error al comparar métricas de regresión: {str(e)}"
        )
        return pd.DataFrame()

def calcular_matriz_confusion_detallada(y_test, y_pred, normalize=None):
    """
    Calcula la matriz de confusión con normalización opcional.
    
    Args:
        y_test: Etiquetas verdaderas
        y_pred: Predicciones del modelo
        normalize: Tipo de normalización ('true', 'pred', 'all', None)
        
    Returns:
        np.ndarray: Matriz de confusión calculada
    """
    from sklearn.metrics import confusion_matrix
    
    try:
        return confusion_matrix(y_test, y_pred, normalize=normalize)
    except Exception as e:
        log_audit(
            usuario="sistema",
            accion="ERROR_MATRIZ_CONFUSION",
            entidad="evaluador",
            id_entidad="N/A",
            detalles=f"Error al calcular matriz de confusión: {str(e)}"
        )
        raise


def calcular_curvas_roc_completas(y_test, y_prob, clases):
    """
    Calcula curvas ROC para clasificación binaria y multiclase.
    
    Args:
        y_test: Etiquetas verdaderas
        y_prob: Probabilidades predichas
        clases: Lista de clases
        
    Returns:
        dict: Diccionario con datos de curvas ROC y AUC
    """
    from sklearn.metrics import roc_curve, auc
    from sklearn.preprocessing import label_binarize
    import scipy.sparse as sp
    
    try:
        es_multiclase = len(clases) > 2
        
        if es_multiclase:
            # Para multiclase, binarizar las etiquetas
            y_bin = label_binarize(y_test, classes=np.unique(y_test))
            
            # Convertir a array denso si es matriz sparse
            if sp.issparse(y_bin):
                y_bin = sp.csr_matrix(y_bin).toarray()
            else:
                y_bin = np.array(y_bin)
            
            # Calcular AUC para cada clase
            aucs = []
            curvas_roc = {}
            
            for i, clase in enumerate(clases):
                fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
                auc_valor = auc(fpr, tpr)
                aucs.append(auc_valor)
                curvas_roc[str(clase)] = {
                    'fpr': fpr.tolist(),
                    'tpr': tpr.tolist(),
                    'auc': auc_valor
                }
            
            auc_promedio = np.mean(aucs)
            
            return {
                'es_multiclase': True,
                'auc_promedio': auc_promedio,
                'aucs_por_clase': aucs,
                'curvas_roc': curvas_roc
            }
        else:
            # Para binario, usar la probabilidad de la clase positiva
            if len(y_prob.shape) > 1 and y_prob.shape[1] > 1:
                y_prob_pos = y_prob[:, 1]
            else:
                y_prob_pos = y_prob
            
            fpr, tpr, _ = roc_curve(y_test, y_prob_pos)
            auc_valor = auc(fpr, tpr)
            
            return {
                'es_multiclase': False,
                'auc_valor': auc_valor,
                'fpr': fpr.tolist(),
                'tpr': tpr.tolist()
            }
            
    except Exception as e:
        log_audit(
            usuario="sistema",
            accion="ERROR_CURVAS_ROC",
            entidad="evaluador",
            id_entidad="N/A",
            detalles=f"Error al calcular curvas ROC: {str(e)}"
        )
        raise


def crear_dataframe_comparacion_regresion(modelos_dict, X_test, y_test):
    """
    Crea un DataFrame para comparar predicciones de múltiples modelos de regresión.
    
    Args:
        modelos_dict (dict): Diccionario con nombre_modelo: {"modelo": objeto_modelo}
        X_test: Datos de prueba
        y_test: Valores reales
        
    Returns:
        pd.DataFrame: DataFrame con columnas Real y predicciones de cada modelo
    """
    import pandas as pd
    import numpy as np
    
    # Convertir datos si son listas
    if isinstance(X_test, list):
        X_test = np.array(X_test)
    if isinstance(y_test, list):
        y_test = np.array(y_test)
    
    # Crear DataFrame base
    pred_df = pd.DataFrame()
    pred_df['Real'] = y_test
    
    # Agregar predicciones de cada modelo
    for nombre, info in modelos_dict.items():
        try:
            predicciones = info['modelo'].predict(X_test)
            pred_df[nombre] = predicciones
        except Exception:
            log_audit(
                usuario="sistema",
                accion="ERROR_PREDICCION_MODELO_REGRESION",
                entidad="evaluador",
                id_entidad=nombre,
                detalles=f"Error al generar predicciones para {nombre}"
            )
            # Continuar con otros modelos
            continue
    
    return pred_df

def generar_datos_grafico_comparacion_regresion(modelos_dict, X_test, y_test):
    """
    Genera los datos necesarios para crear gráficos de comparación de regresión.
    
    Args:
        modelos_dict (dict): Diccionario con modelos
        X_test: Datos de prueba
        y_test: Valores reales
        
    Returns:
        dict: Datos estructurados para gráficos
    """
    
    # Crear DataFrame de comparación
    pred_df = crear_dataframe_comparacion_regresion(modelos_dict, X_test, y_test)
    
    # Calcular rango para línea de referencia
    min_val = float(pred_df['Real'].min())
    max_val = float(pred_df['Real'].max())
    
    # Preparar datos para cada modelo
    datos_modelos = {}
    for nombre in modelos_dict.keys():
        if nombre in pred_df.columns:
            datos_modelos[nombre] = {
                'x': pred_df['Real'].values,
                'y': pred_df[nombre].values
            }
    
    return {
        'dataframe': pred_df,
        'rango_referencia': {'min': min_val, 'max': max_val},
        'datos_modelos': datos_modelos
    }
