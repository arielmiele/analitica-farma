"""
Módulo para la evaluación detallada de modelos de machine learning.
"""
from typing import Dict, Optional
import numpy as np
import pandas as pd
from src.audit.logger import log_audit
from src.database.modelos_db import listar_benchmarkings
from src.errores import ErrorDeOperacion

def obtener_ultimos_benchmarkings(
    limite: int,
    id_usuario: Optional[int],
    id_sesion: str,
    usuario: str
) -> list:
    """
    Obtiene los últimos benchmarkings ejecutados.
    
    Args:
        limite: Número máximo de resultados a devolver
        id_usuario: ID del usuario para filtrar
        id_sesion (str): ID de sesión para trazabilidad
        usuario (str): Usuario que ejecuta la acción
        
    Returns:
        list: Lista de benchmarkings
    """
    try:
        return [
            {
                "id": fila['id'],
                "tipo_problema": fila['tipo_problema'],
                "variable_objetivo": fila['variable_objetivo'],
                "modelos_exitosos": fila['cant_exitosos'],
                "modelos_fallidos": fila['cant_fallidos'],
                "mejor_modelo": fila['mejor_modelo'],
                "fecha": fila['fecha_ejecucion']
            }
            for fila in listar_benchmarkings(limite, id_usuario)
        ]
    
    except Exception as e:
        log_audit(
            usuario=usuario,
            accion="ERROR_OBTENER_BENCHMARKINGS",
            entidad="evaluador",
            id_entidad="N/A",
            detalles=f"Error al obtener últimos benchmarkings: {str(e)}",
            id_sesion=id_sesion
        )
        raise ErrorDeOperacion(f"No se pudieron obtener los benchmarkings anteriores: {e}") from e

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

def comparar_metricas_regresion(modelos_dict, X_test, y_test, *, id_sesion, usuario):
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
            usuario=usuario,
            accion="ERROR_COMPARAR_METRICAS_REGRESION",
            entidad="evaluador",
            id_entidad="N/A",
            detalles=f"Error al comparar métricas de regresión: {str(e)}",
            id_sesion=id_sesion
        )
        raise ErrorDeOperacion(f"No se pudieron comparar las métricas: {e}") from e

def calcular_matriz_confusion_detallada(y_test, y_pred, normalize=None, etiquetas=None, *, id_sesion, usuario):
    """
    Calcula la matriz de confusión con normalización opcional.

    Args:
        y_test: Etiquetas verdaderas
        y_pred: Predicciones del modelo
        normalize: Tipo de normalización ('true', 'pred', 'all', None)
        etiquetas: Etiquetas de filas y columnas, en orden; sin ellas, las que aparecen
            en y_test o en y_pred

    Returns:
        np.ndarray: Matriz de confusión calculada
    """
    from sklearn.metrics import confusion_matrix

    try:
        return confusion_matrix(y_test, y_pred, labels=etiquetas, normalize=normalize)
    except Exception as e:
        log_audit(
            usuario=usuario,
            accion="ERROR_MATRIZ_CONFUSION",
            entidad="evaluador",
            id_entidad="N/A",
            detalles=f"Error al calcular matriz de confusión: {str(e)}",
            id_sesion=id_sesion
        )
        raise


def posiciones_con_curva(y_test, clases) -> list[int]:
    """
    Qué clases del modelo admiten curva ROC y Precision-Recall, como posiciones en `clases`
    (las columnas de predict_proba). En binario solo se traza la segunda.

    Cada curva es de una clase contra el resto: necesita casos de ella y casos de otras.
    """
    y_test = np.asarray(y_test)
    candidatas = [1] if len(clases) == 2 else range(len(clases))
    return [i for i in candidatas if 0 < np.sum(y_test == clases[i]) < len(y_test)]


def calcular_curvas_roc_completas(y_test, y_prob, clases, *, id_sesion, usuario):
    """
    Calcula curvas ROC para clasificación binaria y multiclase.
    
    Args:
        y_test: Etiquetas verdaderas
        y_prob: Probabilidades predichas, una columna por clase del modelo
        clases: Clases del modelo (classes_), en el orden de esas columnas
        
    Returns:
        dict: Diccionario con datos de curvas ROC y AUC. El promedio es de las clases con curva
    """
    from sklearn.metrics import roc_curve, auc
    
    try:
        y_test = np.asarray(y_test)
        curvas_roc = {}
        for i in posiciones_con_curva(y_test, clases):
            fpr, tpr, _ = roc_curve(y_test == clases[i], y_prob[:, i])
            curvas_roc[str(clases[i])] = {'fpr': fpr.tolist(), 'tpr': tpr.tolist(), 'auc': auc(fpr, tpr)}
        aucs = [curva['auc'] for curva in curvas_roc.values()]

        if len(clases) > 2:
            return {
                'es_multiclase': True,
                'auc_promedio': np.mean(aucs),
                'aucs_por_clase': aucs,
                'curvas_roc': curvas_roc
            }
        curva = curvas_roc[str(clases[1])]
        return {'es_multiclase': False, 'auc_valor': curva['auc'], 'fpr': curva['fpr'], 'tpr': curva['tpr']}
            
    except Exception as e:
        log_audit(
            usuario=usuario,
            accion="ERROR_CURVAS_ROC",
            entidad="evaluador",
            id_entidad="N/A",
            detalles=f"Error al calcular curvas ROC: {str(e)}",
            id_sesion=id_sesion
        )
        raise


def crear_dataframe_comparacion_regresion(modelos_dict, X_test, y_test, *, id_sesion, usuario):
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
                usuario=usuario,
                accion="ERROR_PREDICCION_MODELO_REGRESION",
                entidad="evaluador",
                id_entidad=nombre,
                detalles=f"Error al generar predicciones para {nombre}",
                id_sesion=id_sesion
            )
            # Continuar con otros modelos
            continue
    
    return pred_df

def generar_datos_grafico_comparacion_regresion(modelos_dict, X_test, y_test, *, id_sesion, usuario):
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
    pred_df = crear_dataframe_comparacion_regresion(
        modelos_dict, X_test, y_test, id_sesion=id_sesion, usuario=usuario
    )
    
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
