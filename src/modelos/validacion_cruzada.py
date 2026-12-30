"""
Módulo de Validación Cruzada - Lógica de Negocio
Contiene toda la lógica de cálculos, análisis y procesamiento de validación cruzada.
Separado de la UI para mantener la arquitectura Model-View.
"""

import numpy as np
from datetime import datetime
from sklearn.model_selection import learning_curve, cross_val_score, StratifiedKFold, KFold
from src.audit.logger import log_audit
from src.config.ajustes import SEMILLA
from src.modelos import diagnostico_ajuste
from src.modelos.modelo_serializer import nombre_estimador

def verificar_datos_para_validacion(
    resultados_benchmarking: dict, id_sesion: str, usuario: str, auditar: bool = True
) -> dict:
    """
    Verifica si los datos necesarios están disponibles para la validación cruzada.
    
    Args:
        resultados_benchmarking: Diccionario con resultados del benchmarking
        id_sesion (str): ID de la sesión actual para trazabilidad
        usuario (str): Usuario que ejecuta la operación
        auditar (bool): False al redibujar la página, para no repetir filas en la auditoría
    Returns:
        dict: Información sobre disponibilidad de datos
    """
    campos_requeridos = ['tipo_problema', 'variable_objetivo', 'total_filas']
    campos_faltantes = [campo for campo in campos_requeridos if campo not in resultados_benchmarking]
    if campos_faltantes:
        if auditar:
            log_audit(
                usuario=usuario,
                accion="DATOS_INCOMPLETOS_VALIDACION",
                entidad="validacion_cruzada",
                id_entidad="N/A",
                detalles=f"Faltan campos: {', '.join(campos_faltantes)}",
                id_sesion=id_sesion
            )
        return {
            'datos_ok': False,
            'mensaje': f"Información incompleta del benchmarking: faltan {', '.join(campos_faltantes)}",
            'solucion': "Ejecute un nuevo benchmarking para obtener toda la información necesaria"
        }
    if 'X_test' not in resultados_benchmarking or 'y_test' not in resultados_benchmarking:
        if auditar:
            log_audit(
                usuario=usuario,
                accion="DATOS_TEST_NO_DISPONIBLES",
                entidad="validacion_cruzada",
                id_entidad="N/A",
                detalles="Faltan datos de prueba para validación cruzada",
                id_sesion=id_sesion
            )
        return {
            'datos_ok': False,
            'mensaje': "Datos de prueba no disponibles",
            'solucion': "Los datos de prueba son necesarios para las visualizaciones. Ejecute un nuevo benchmarking"
        }
    if not resultados_benchmarking.get('modelos_exitosos'):
        if auditar:
            log_audit(
                usuario=usuario,
                accion="NO_MODELOS_EXITOSOS",
                entidad="validacion_cruzada",
                id_entidad="N/A",
                detalles="No hay modelos exitosos disponibles para validación cruzada",
                id_sesion=id_sesion
            )
        return {
            'datos_ok': False,
            'mensaje': "No hay modelos exitosos disponibles",
            'solucion': "Ejecute un benchmarking que produzca al menos un modelo válido"
        }
    if auditar:
        log_audit(
            usuario=usuario,
            accion="DATOS_VALIDACION_OK",
            entidad="validacion_cruzada",
            id_entidad="N/A",
            detalles="Todos los datos necesarios están disponibles para validación cruzada",
            id_sesion=id_sesion
        )
    return {
        'datos_ok': True,
        'mensaje': "Todos los datos necesarios están disponibles",
        'solucion': ""
    }

def _particiones(tipo_problema: str, folds: int):
    """Los pliegues, mezclando las filas; en clasificación, con las clases repartidas."""
    estrategia = StratifiedKFold if tipo_problema == 'clasificacion' else KFold
    return estrategia(n_splits=folds, shuffle=True, random_state=SEMILLA)


def datos_para_validar(resultados_benchmarking: dict):
    """
    Con qué datos se valida: los de entrenamiento, para no usar la prueba en el diagnóstico.
    Los benchmarkings anteriores solo guardaban la prueba.

    Returns:
        tuple: (X, y, 'entrenamiento' o 'prueba')
    """
    if resultados_benchmarking.get('X_train') is not None:
        sufijo, origen = 'train', 'entrenamiento'
    else:
        sufijo, origen = 'test', 'prueba'
    # dtype: en Supabase un faltante vuelve como None
    return (np.array(resultados_benchmarking[f'X_{sufijo}'], dtype=float),
            np.array(resultados_benchmarking[f'y_{sufijo}']), origen)


def ejecutar_validacion_cruzada_completa(modelo, X, y, tipo_problema, id_sesion: str, usuario: str, cv_folds=5, metrica=None) -> dict:
    """
    Ejecuta validación cruzada completa con estadísticas detalladas.
    
    Args:
        modelo: Objeto modelo de scikit-learn
        X: Features
        y: Variable objetivo
        tipo_problema: 'clasificacion' o 'regresion'
        id_sesion (str): ID de la sesión actual para trazabilidad
        usuario (str): Usuario que ejecuta la operación
        cv_folds: Número de folds
        metrica (str): Métrica en clasificación; 'accuracy' si no se indica
    Returns:
        dict: Resultados completos de validación cruzada
    """
    try:
        scoring = (metrica or 'accuracy') if tipo_problema == 'clasificacion' else 'r2'
        cv_scores = cross_val_score(
            modelo, X, y,
            cv=_particiones(tipo_problema, cv_folds),
            scoring=scoring,
            n_jobs=-1
        )
        # Sin esto un puntaje NaN pasaría por bueno: no es menor que ningún umbral
        if np.isnan(cv_scores).any():
            raise ValueError("no se pudo calcular el puntaje de alguna partición; probar con menos folds")
        log_audit(
            usuario=usuario,
            accion="VALIDACION_CRUZADA_OK",
            entidad="validacion_cruzada",
            id_entidad=nombre_estimador(modelo),
            detalles=f"Validación cruzada ejecutada correctamente. Media: {np.mean(cv_scores):.3f}",
            id_sesion=id_sesion
        )
        return {
            'cv_scores': cv_scores.tolist(),
            'mean_score': float(np.mean(cv_scores)),
            'std_score': float(np.std(cv_scores)),
            'min_score': float(np.min(cv_scores)),
            'max_score': float(np.max(cv_scores)),
            'variance': float(np.var(cv_scores)),
            'cv_folds': cv_folds,
            'scoring_metric': scoring
        }
    except Exception as e:
        log_audit(
            usuario=usuario,
            accion="ERROR_VALIDACION_CRUZADA",
            entidad="validacion_cruzada",
            id_entidad=nombre_estimador(modelo),
            detalles=f"Error en validación cruzada: {str(e)}",
            id_sesion=id_sesion
        )
        return {
            'error': f'Error en validación cruzada: {str(e)}',
            'solucion': 'Verifique que el modelo sea compatible con los datos proporcionados'
        }

def generar_curvas_aprendizaje_reales(
    modelo, X, y, tipo_problema, id_sesion: str, usuario: str, metrica=None, cv_folds=5, n_puntos=10
) -> dict:
    """
    Genera curvas de aprendizaje reales usando learning_curve de scikit-learn.
    
    Args:
        modelo: Objeto modelo de scikit-learn
        X: Features
        y: Variable objetivo
        tipo_problema: 'clasificacion' o 'regresion'
        id_sesion (str): ID de la sesión actual para trazabilidad
        usuario (str): Usuario que ejecuta la operación
        metrica (str): Métrica en clasificación; 'accuracy' si no se indica
        cv_folds: Número de folds
        n_puntos: Cuántos tamaños de entrenamiento probar
    Returns:
        dict: Resultados de curvas de aprendizaje
    """
    try:
        scoring = (metrica or 'accuracy') if tipo_problema == 'clasificacion' else 'r2'
        train_sizes = np.linspace(0.1, 1.0, n_puntos)
        try:
            result = learning_curve(
                modelo, X, y,
                train_sizes=train_sizes,
                cv=_particiones(tipo_problema, cv_folds),
                scoring=scoring,
                n_jobs=-1,
                # Sin mezclar, los tamaños chicos serían las primeras filas, quizá de una sola clase
                shuffle=True,
                random_state=SEMILLA
            )
            train_sizes_abs = result[0]
            train_scores = result[1] 
            validation_scores = result[2]
        except Exception as learning_error:
            log_audit(
                usuario=usuario,
                accion="ERROR_CURVAS_APRENDIZAJE",
                entidad="validacion_cruzada",
                id_entidad=nombre_estimador(modelo),
                detalles=f"Error en curvas de aprendizaje: {str(learning_error)}",
                id_sesion=id_sesion
            )
            return {
                'error': f'Error en curvas de aprendizaje: {str(learning_error)}',
                'solucion': 'Se usará validación cruzada simple en su lugar'
            }
        # Un tamaño en el que no se pudo ajustar algún pliegue (una sola clase) queda sin valor
        con_valor = ~np.isnan(train_scores).any(axis=1) & ~np.isnan(validation_scores).any(axis=1)
        if not con_valor.any():
            raise ValueError("ningún tamaño de entrenamiento permitió ajustar el modelo")
        train_sizes_abs = train_sizes_abs[con_valor]
        train_scores, validation_scores = train_scores[con_valor], validation_scores[con_valor]
        train_scores_mean = np.mean(train_scores, axis=1)
        train_scores_std = np.std(train_scores, axis=1)
        validation_scores_mean = np.mean(validation_scores, axis=1)
        validation_scores_std = np.std(validation_scores, axis=1)
        overfitting_gap = train_scores_mean - validation_scores_mean
        log_audit(
            usuario=usuario,
            accion="CURVAS_APRENDIZAJE_OK",
            entidad="validacion_cruzada",
            id_entidad=nombre_estimador(modelo),
            detalles=f"Curvas de aprendizaje generadas correctamente. Gap final: {float(overfitting_gap[-1]):.3f}",
            id_sesion=id_sesion
        )
        return {
            'train_sizes': train_sizes_abs.tolist(),
            'train_scores_mean': train_scores_mean.tolist(),
            'train_scores_std': train_scores_std.tolist(),
            'validation_scores_mean': validation_scores_mean.tolist(),
            'validation_scores_std': validation_scores_std.tolist(),
            'overfitting_gap': overfitting_gap.tolist(),
            'final_gap': float(overfitting_gap[-1]),
            'max_gap': float(np.max(overfitting_gap)),
            'gap_trend': 'creciente' if overfitting_gap[-1] > overfitting_gap[0] else 'decreciente',
            'scoring_metric': scoring
        }
    except Exception as e:
        log_audit(
            usuario=usuario,
            accion="ERROR_GENERAR_CURVAS_APRENDIZAJE",
            entidad="validacion_cruzada",
            id_entidad=nombre_estimador(modelo),
            detalles=f"Error generando curvas de aprendizaje: {str(e)}",
            id_sesion=id_sesion
        )
        return {
            'error': f'Error generando curvas de aprendizaje: {str(e)}',
            'solucion': 'Verifique que haya suficientes datos para generar curvas de aprendizaje'
        }

def generar_analisis_completo_validacion_cruzada(
    modelo, resultados_benchmarking, id_sesion: str, usuario: str, al_avanzar=None, cv_folds=5, n_puntos=10
) -> dict:
    """
    Función principal que genera el análisis completo de validación cruzada.
    
    Args:
        modelo: Información del modelo incluyendo objeto serializado
        resultados_benchmarking: Resultados del benchmarking
        id_sesion (str): ID de la sesión actual para trazabilidad
        usuario (str): Usuario que ejecuta la operación
        al_avanzar (callable, opcional): al_avanzar(fase, 3, texto) al empezar cada fase
        cv_folds: Número de folds, para la validación y para las curvas
        n_puntos: Puntos de la curva de aprendizaje
    Returns:
        dict: Análisis completo con curvas, diagnóstico y recomendaciones
    """
    try:
        modelo_objeto = modelo.get('modelo_objeto')
        if modelo_objeto is None:
            log_audit(
                usuario=usuario,
                accion="ERROR_OBJETO_MODELO",
                entidad="validacion_cruzada",
                id_entidad=modelo.get('nombre', 'N/A'),
                detalles="Objeto del modelo no disponible para validación cruzada",
                id_sesion=id_sesion
            )
            return {
                'error': 'Objeto del modelo no disponible para validación cruzada',
                'solucion': 'Ejecute un nuevo benchmarking que incluya modelos serializados'
            }
        X, y, origen = datos_para_validar(resultados_benchmarking)
        tipo_problema = resultados_benchmarking.get('tipo_problema', 'clasificacion')
        # Los benchmarkings anteriores no guardaban la métrica: usaban accuracy
        metrica = resultados_benchmarking.get('metrica_cv')
        # Las fases son las llamadas largas de scikit-learn: dentro de cada una no hay avance que informar
        avisar = al_avanzar or (lambda *_: None)
        avisar(0, 3, "Validación cruzada (1 de 3)")
        cv_results = ejecutar_validacion_cruzada_completa(
            modelo_objeto, X, y, tipo_problema, id_sesion, usuario, cv_folds=cv_folds, metrica=metrica
        )
        if 'error' in cv_results:
            return cv_results
        avisar(1, 3, "Curvas de aprendizaje (2 de 3)")
        learning_results = generar_curvas_aprendizaje_reales(
            modelo_objeto, X, y, tipo_problema, id_sesion, usuario, metrica=metrica,
            cv_folds=cv_folds, n_puntos=n_puntos
        )
        if 'error' in learning_results:
            return learning_results
        avisar(2, 3, "Diagnóstico y recomendaciones (3 de 3)")
        diagnostico = diagnostico_ajuste.diagnosticar(cv_results, learning_results, tipo_problema)
        recomendaciones = diagnostico_ajuste.recomendar(
            diagnostico, cv_results, learning_results, modelo, resultados_benchmarking
        )
        log_audit(
            usuario=usuario,
            accion="DIAGNOSTICO_AVANZADO_OK",
            entidad="validacion_cruzada",
            id_entidad=modelo['nombre'],
            detalles=f"Veredicto: {diagnostico['veredicto']}. Brecha final: {diagnostico['brecha']:.3f}",
            id_sesion=id_sesion
        )
        log_audit(
            usuario=usuario,
            accion="RECOMENDACIONES_AVANZADAS_OK",
            entidad="validacion_cruzada",
            id_entidad=modelo['nombre'],
            detalles=f"Recomendaciones generadas: {len(recomendaciones)}",
            id_sesion=id_sesion
        )
        resultados = {
            'modelo': modelo['nombre'],
            'tipo_problema': tipo_problema,
            'cv_scores': cv_results['cv_scores'],
            'cv_results_completos': cv_results,
            'learning_curves': learning_results,
            'diagnostico': diagnostico,
            'recomendaciones': recomendaciones,
            'datos_disponibles': {
                'origen': origen,
                'filas': X.shape[0],
            },
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        avisar(3, 3, "Listo")
        log_audit(
            usuario=usuario,
            accion="ANALISIS_VALIDACION_CRUZADA_OK",
            entidad="validacion_cruzada",
            id_entidad=modelo.get('nombre', 'N/A'),
            detalles=f"Análisis completo de validación cruzada generado para modelo: {modelo['nombre']}",
            id_sesion=id_sesion
        )
        return resultados
    except Exception as e:
        log_audit(
            usuario=usuario,
            accion="ERROR_VALIDACION_CRUZADA",
            entidad="validacion_cruzada",
            id_entidad="N/A",
            detalles=f"Error en análisis de validación cruzada: {str(e)}",
            id_sesion=id_sesion
        )
        return {
            'error': f'Error generando análisis de validación cruzada: {str(e)}',
            'solucion': 'Verifique que el modelo y los datos estén disponibles correctamente'
        }
