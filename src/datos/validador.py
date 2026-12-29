"""
Módulo para validar la estructura de datos y variables objetivo.
"""
import pandas as pd
from src.audit.logger import log_audit
from src.datos.fechas import casi_fecha, es_ambigua, es_columna_fecha, leer_fechas

def validar_variable_objetivo(df, variable_objetivo, tipo_problema, id_sesion, usuario, es_nuevo=None):
    """
    Valida que la variable objetivo sea adecuada para el tipo de problema.
    
    Args:
        df (pd.DataFrame): DataFrame con los datos
        variable_objetivo (str): Nombre de la columna objetivo
        tipo_problema (str): 'regresion' o 'clasificacion'
        id_sesion (str): ID de sesión para trazabilidad
        usuario (str): Usuario que ejecuta la acción
        es_nuevo (callable): es_nuevo(evento) dice si todavía no se auditó. La página llama
            en cada redibujo; sin este argumento se audita siempre
    
    Returns:
        tuple: (bool, str) indicando si es válida y un mensaje
    """
    def auditar(accion, id_entidad, detalles):
        if es_nuevo is None or es_nuevo(f"{accion}:{variable_objetivo}:{detalles}"):
            log_audit(
                usuario=usuario,
                accion=accion,
                entidad="validador",
                id_entidad=id_entidad,
                detalles=detalles,
                id_sesion=id_sesion
            )

    try:
        # Verificar que la variable existe
        if variable_objetivo not in df.columns:
            return False, f"La variable '{variable_objetivo}' no existe en el dataset"
        
        # Verificar si hay valores nulos
        nulos = df[variable_objetivo].isna().sum()
        if nulos > 0:
            porcentaje = (nulos / len(df)) * 100
            if porcentaje > 20:
                return False, f"La variable objetivo tiene {nulos} valores nulos ({porcentaje:.1f}%). Se recomienda seleccionar otra variable o imputar los valores faltantes."
            else:
                auditar(
                    "ADVERTENCIA_VARIABLE_OBJETIVO_NULOS",
                    variable_objetivo,
                    f"La variable objetivo tiene {nulos} valores nulos ({porcentaje:.1f}%)",
                )
        
        # Validaciones específicas según el tipo de problema
        if tipo_problema == "regresion":
            # Para regresión, verificar que sea numérica
            if not pd.api.types.is_numeric_dtype(df[variable_objetivo]):
                return False, f"La variable '{variable_objetivo}' no es numérica. Para regresión, la variable objetivo debe ser numérica."
            
            # Verificar variabilidad (no constante)
            if df[variable_objetivo].nunique() <= 1:
                return False, f"La variable '{variable_objetivo}' es constante. Una variable objetivo debe tener variabilidad."
                
        elif tipo_problema == "clasificacion":
            # Para clasificación, verificar número de clases
            n_clases = df[variable_objetivo].nunique()
            
            if n_clases <= 1:
                return False, f"La variable '{variable_objetivo}' solo tiene una clase. Para clasificación, se necesitan al menos dos clases."
            
            if n_clases > 10:
                return False, f"La variable '{variable_objetivo}' tiene {n_clases} clases. Se recomienda usar una variable con menos clases para clasificación."
            
            # Verificar balance de clases
            clase_counts = df[variable_objetivo].value_counts(normalize=True)
            clase_min = clase_counts.min()
            
            if clase_min < 0.01:  # Menos del 1% de los datos
                return False, f"Hay clases con muy pocos ejemplos ({clase_min*100:.2f}% del total). Esto puede afectar el rendimiento del modelo."
        
        return True, "Variable objetivo válida"
        
    except Exception as e:
        auditar("ERROR_VALIDAR_VARIABLE_OBJETIVO", "N/A", f"Error al validar variable objetivo: {str(e)}")
        return False, f"Error al validar la variable objetivo: {str(e)}"


def validar_estructura(df, configuracion, id_sesion, usuario, es_nuevo=None):
    """
    Valida la estructura completa del dataset para el problema especificado.
    
    Args:
        df (pd.DataFrame): DataFrame con los datos
        configuracion (dict): Diccionario con la configuración del modelo
        id_sesion (str): ID de sesión para trazabilidad
        usuario (str): Usuario que ejecuta la acción
        es_nuevo (callable): se pasa a validar_variable_objetivo
    
    Returns:
        tuple: (bool, str) indicando si es válida y un mensaje
    """
    try:
        tipo_problema = configuracion.get("tipo_problema")
        variable_objetivo = configuracion.get("variable_objetivo")
        variables_predictoras = configuracion.get("variables_predictoras", [])
        
        # Validar que existan todos los elementos necesarios
        if not tipo_problema or not variable_objetivo or not variables_predictoras:
            return False, "La configuración está incompleta"
        
        # Validar variable objetivo
        objetivo_valida, mensaje = validar_variable_objetivo(
            df, variable_objetivo, tipo_problema, id_sesion, usuario, es_nuevo
        )
        if not objetivo_valida:
            return False, mensaje
        
        # Validar que las variables predictoras existan
        for var in variables_predictoras:
            if var not in df.columns:
                return False, f"La variable predictora '{var}' no existe en el dataset"
        
        # Validar multicolinealidad entre predictores numéricos
        predictores_numericos = [col for col in variables_predictoras 
                            if pd.api.types.is_numeric_dtype(df[col])]
        
        if len(predictores_numericos) > 1:
            # Aquí se podría implementar detección de multicolinealidad
            # Por ejemplo, calculando la matriz de correlación
            pass
        
        # Si todo está bien, retornar éxito
        return True, "La estructura de datos es válida para el problema especificado"
    
    except Exception as e:
        log_audit(
            usuario=usuario,
            accion="ERROR_VALIDAR_ESTRUCTURA",
            entidad="validador",
            id_entidad="N/A",
            detalles=f"Error al validar estructura: {str(e)}",
            id_sesion=id_sesion
        )
        return False, f"Error al validar la estructura: {str(e)}"


def validar_tipos_datos(df, id_sesion, usuario):
    """
    Valida los tipos de datos de cada columna y detecta inconsistencias.
    
    Args:
        df (pd.DataFrame): DataFrame con los datos
        id_sesion (str): ID de sesión para trazabilidad
        usuario (str): Usuario que ejecuta la acción
        
    Returns:
        list: Lista de diccionarios con errores detectados
    """
    errores = []
    
    try:
        # Revisar cada columna del DataFrame
        for columna in df.columns:
            # Obtener el tipo de datos actual
            tipo_actual = df[columna].dtype  # noqa: F841
            
            # Verificar columnas numéricas que podrían ser categóricas
            if pd.api.types.is_numeric_dtype(df[columna]):
                # Si tiene pocos valores únicos en relación al total, podría ser categórica
                n_unicos = df[columna].nunique()
                if 1 < n_unicos <= 10 and n_unicos / len(df) < 0.05:
                    errores.append({
                        'columna': columna,
                        'mensaje': f"Posible variable categórica codificada como numérica. Tiene {n_unicos} valores únicos.",
                        'sugerencia': "Considerar convertir a tipo categórico",
                        'opciones': ['Mantener como numérica', 'Convertir a categórica']
                    })
            
            # Verificar columnas de texto que podrían ser numéricas
            elif pd.api.types.is_string_dtype(df[columna]):
                # Comprobar si todos los valores no nulos podrían ser números
                valores_no_nulos = df[columna].dropna()
                if len(valores_no_nulos) > 0:
                    # Intentar convertir a numérico
                    try:
                        pd.to_numeric(valores_no_nulos)
                        errores.append({
                            'columna': columna,
                            'mensaje': "Columna de texto contiene solo valores numéricos",
                            'sugerencia': "Convertir a tipo numérico para análisis cuantitativo",
                            'opciones': ['Mantener como texto', 'Convertir a numérico']
                        })
                    except (ValueError, TypeError):
                        pass  # Detección: si no convierte, no es una columna numérica
                    
                    # Verificar si podría ser una fecha
                    if es_columna_fecha(df[columna]):
                        errores.append({
                            'columna': columna,
                            'mensaje': "Columna de texto podría contener fechas",
                            'sugerencia': "Convertir a tipo datetime para análisis temporal",
                            'opciones': ['Mantener como texto', 'Convertir a fecha']
                        })
            
            # Verificar columnas object que podrían ser fechas
            elif pd.api.types.is_object_dtype(df[columna]):
                # Comprobar si podría ser fecha
                if es_columna_fecha(df[columna]):
                    errores.append({
                        'columna': columna,
                        'mensaje': "Columna object podría contener fechas",
                        'sugerencia': "Convertir a tipo datetime para análisis temporal",
                        'opciones': ['Mantener como object', 'Convertir a fecha']
                    })
        
        log_audit(
            usuario=usuario,
            accion="INFO_VALIDACION_TIPOS_DATOS",
            entidad="validador",
            id_entidad="N/A",
            detalles=f"Validación de tipos de datos completada: {len(errores)} problemas encontrados",
            id_sesion=id_sesion
        )
        return errores
        
    except Exception as e:
        log_audit(
            usuario=usuario,
            accion="ERROR_VALIDAR_TIPOS_DATOS",
            entidad="validador",
            id_entidad="N/A",
            detalles=f"Error al validar tipos de datos: {str(e)}",
            id_sesion=id_sesion
        )
        errores.append({
            'columna': 'general',
            'mensaje': f"Error al validar tipos de datos: {str(e)}",
            'sugerencia': "Revisar el formato del archivo de entrada"
        })
        return errores


def problemas(errores):
    """Los hallazgos que requieren atención; las notas y sugerencias no cuentan."""
    return [e for e in errores if not e.get('informativo')]


# Proporción de valores distintos a partir de la cual un texto se toma como identificador. No es 1:
# un lote cargado dos veces ya lo dejaría pasar. Con pocas filas, casi cualquier texto es «distinto».
PROPORCION_IDENTIFICADOR = 0.95
FILAS_PARA_IDENTIFICADOR = 20


def identificadores_de_texto(df):
    """Columnas de texto con casi todos sus valores distintos, sin contar las filas repetidas."""
    # Como texto: una celda con una lista no se puede comparar para buscar repetidos
    unicas = df[~df.astype(str).duplicated()]
    encontrados = []
    for columna in unicas.columns:
        serie = unicas[columna].dropna()
        es_texto = pd.api.types.is_string_dtype(serie) or isinstance(serie.dtype, pd.CategoricalDtype)
        # Las fechas se revisan aparte, en validar_fechas
        if not es_texto or len(serie) < FILAS_PARA_IDENTIFICADOR or leer_fechas(serie) is not None:
            continue
        if serie.nunique() / len(serie) >= PROPORCION_IDENTIFICADOR:
            encontrados.append(columna)
    return encontrados


def validar_fechas(df, id_sesion, usuario):
    """
    Valida columnas de fecha para asegurar que sean útiles en ML, no solo formato.
    
    Args:
        df (pd.DataFrame): DataFrame con los datos
        id_sesion (str): ID de sesión para trazabilidad
        usuario (str): Usuario que ejecuta la acción
    
    Returns:
        list: Lista de advertencias/errores relevantes para ML
    """
    errores = []
    
    try:
        # Se decide por el contenido, no por el nombre de la columna
        for columna in df.columns:
            serie = df[columna]
            lectura = leer_fechas(serie)

            if lectura is None:
                casi = casi_fecha(serie)
                if casi:
                    errores.append({
                        'columna': columna,
                        'mensaje': f"Casi todos los valores son fechas, pero {casi['no_leidos']} de "
                                   f"{casi['total']} no se leen: la columna se trata como texto.",
                        'sugerencia': "Corregir esos valores en el archivo y volver a cargarlo.",
                        'ejemplos': casi['ejemplos']
                    })
                continue

            serie_fecha, formato = lectura
            if es_ambigua(serie, formato):
                errores.append({
                    'columna': columna,
                    'mensaje': "Las fechas se pueden leer como día/mes o mes/día: se leen como día/mes.",
                    'informativo': True
                })
            
            n_nulos = serie_fecha.isna().sum()
            total = len(serie_fecha)
            n_unicos = serie_fecha.nunique(dropna=True)
            rango = None
            if not serie_fecha.dropna().empty:
                try:
                    rango = (serie_fecha.max() - serie_fecha.min()).days
                except (TypeError, OverflowError):
                    # Fechas que no se pueden restar entre sí: no se sugiere derivar variables
                    rango = None
            
            # 1. Demasiados nulos
            if n_nulos > total * 0.2:
                errores.append({
                    'columna': columna,
                    'mensaje': f"Más del 20% de los valores de fecha son nulos o inválidos ({n_nulos} de {total}).",
                    'sugerencia': "Imputar o eliminar filas nulas para usar la fecha en ML."
                })
            
            # 2. No convertible a fecha
            if n_nulos == total:
                errores.append({
                    'columna': columna,
                    'mensaje': "Ningún valor es convertible a fecha.",
                    'sugerencia': "Revisar el formato o el contenido de la columna."
                })
                continue
            
            # 3. Todos los valores únicos (posible identificador)
            if n_unicos == total - n_nulos:
                errores.append({
                    'columna': columna,
                    'mensaje': "Todos los valores de fecha son únicos. Probablemente es un identificador y no aporta valor para ML.",
                    'sugerencia': "Evitar usar esta columna como predictor. Considerar extraer componentes como año, mes, día.",
                    'es_identificador': True
                })
            
            # 4. Sin variabilidad temporal
            if rango is not None and rango < 2:
                errores.append({
                    'columna': columna,
                    'mensaje': f"La columna de fecha tiene muy poca variabilidad temporal (rango: {rango} días).",
                    'sugerencia': "Verificar si la columna aporta información útil para ML."
                })
            
            # 5. Fechas futuras (opcional, solo si la mayoría son futuras)
            hoy = pd.Timestamp.today()
            n_futuras = (serie_fecha > hoy).sum()
            if n_futuras > total * 0.5:
                errores.append({
                    'columna': columna,
                    'mensaje': "Más del 50% de las fechas están en el futuro.",
                    'sugerencia': "Verifique si esto tiene sentido para el dominio del problema."
                })
            
            # 6. Sugerir extracción de componentes si la columna es válida
            if n_nulos < total * 0.2 and n_unicos < total * 0.9 and rango is not None and rango >= 2:
                errores.append({
                    'columna': columna,
                    'mensaje': "Columna de fecha válida para ML, pero se recomienda extraer variables como año, mes, día, día de la semana, o diferencias temporales.",
                    'sugerencia': "Utilice la función de transformación para crear variables derivadas de la fecha.",
                    'informativo': True,
                    'derivable': True
                })
        
        log_audit(
            usuario=usuario,
            accion="INFO_VALIDACION_FECHAS",
            entidad="validador",
            id_entidad="N/A",
            detalles=f"Validación avanzada de fechas para ML completada: {len(errores)} advertencias/errores.",
            id_sesion=id_sesion
        )
        return errores
        
    except Exception as e:
        log_audit(
            usuario=usuario,
            accion="ERROR_VALIDAR_FECHAS",
            entidad="validador",
            id_entidad="N/A",
            detalles=f"Error al validar fechas: {str(e)}",
            id_sesion=id_sesion
        )
        errores.append({
            'columna': 'general',
            'mensaje': f"Error al validar fechas: {str(e)}",
            'sugerencia': "Revisar el formato y contenido de las columnas de fecha."
        })
        return errores


# FIN DEL MÓDULO: Se eliminaron las funciones detectar_formatos_fecha, validar_unidades y detectar_inconsistencias por no ser necesarias en la arquitectura y flujo actual.
