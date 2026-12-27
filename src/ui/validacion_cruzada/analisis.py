"""
Módulo de análisis UI para Validación Cruzada - Analítica Farma
Contiene funciones de UI para ejecutar y mostrar análisis de validación cruzada.
La lógica de cálculos está en src.modelos.validacion_cruzada
"""

import streamlit as st
from src.modelos.recomendador import generar_recomendaciones_completas
from src.modelos.validacion_cruzada import (
    verificar_datos_para_validacion,
    generar_analisis_completo_validacion_cruzada
)
from src.audit.logger import log_audit
from src.state.estado import estado
from src.ui.progreso import barra_de_progreso

# Instancias de servicios


def verificar_datos_disponibles(resultados_benchmarking, id_sesion: str, usuario: str, auditar: bool = True):
    """
    Verifica si los datos necesarios están disponibles para la validación cruzada.
    Delegando a la lógica de negocio.
    """
    return verificar_datos_para_validacion(resultados_benchmarking, id_sesion, usuario, auditar=auditar)


def ejecutar_analisis_completo(modelo, configuracion, resultados_benchmarking, id_sesion: str, usuario: str):
    """Ejecuta el análisis completo de validación cruzada."""
    st.subheader(":material/science: Análisis de Validación Cruzada")
    
    # Verificar datos básicos necesarios
    # Se redibuja con cada interacción: la comprobación no audita, salvo la primera falla
    datos_disponibles = verificar_datos_disponibles(resultados_benchmarking, id_sesion, usuario, auditar=False)
    if not datos_disponibles['datos_ok']:
        if estado.primera_vez("VALIDACION_CRUZADA:datos_no_disponibles"):
            verificar_datos_disponibles(resultados_benchmarking, id_sesion, usuario)
        st.error(f"{datos_disponibles['mensaje']}")
        st.info(datos_disponibles['solucion'])
        return
    
    # Verificar modelo objeto
    if 'modelo_objeto' not in modelo:
        st.error("Objeto del modelo no disponible para re-entrenamiento")
        st.info("Entrenar de nuevo, o cargar un entrenamiento con modelos guardados.")
        return
    
    # Mostrar información de datos disponibles
    with st.expander("Información de datos disponibles", icon=":material/dataset:", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"**Variable objetivo:** {resultados_benchmarking.get('variable_objetivo', 'N/A')}")
            st.write(f"**Total de filas:** {resultados_benchmarking.get('total_filas', 'N/A')}")
            st.write(f"**Tipo de problema:** {resultados_benchmarking.get('tipo_problema', 'N/A')}")
        with col2:
            st.write(f"**% datos de prueba:** {resultados_benchmarking.get('porcentaje_test', 'N/A')}%")
            st.write(f"**Columnas originales:** {len(resultados_benchmarking.get('columnas_originales', []))}")
            if resultados_benchmarking.get('tiene_label_encoder'):
                st.write("**Codificación:** Aplicada (clasificación)")
    
    if resultados_benchmarking.get('X_train') is None:
        st.info(
            "Este entrenamiento es anterior y se valida con los datos de prueba, que son pocos. "
            "Entrenar de nuevo permite validar con los datos de entrenamiento."
        )

    # Botón para ejecutar análisis
    if st.button("**Ejecutar Análisis Completo de Validación**", icon=":material/science:", type="primary"):
        nombre = modelo.get('nombre', 'N/A')
        log_audit(
            usuario=usuario,
            accion="INICIO_ANALISIS_VALIDACION_CRUZADA",
            entidad="validacion_cruzada",
            id_entidad=nombre,
            detalles=f"Inicio de análisis de validación cruzada para modelo: {nombre}",
            id_sesion=id_sesion
        )
        verificar_datos_disponibles(resultados_benchmarking, id_sesion, usuario)
        realizar_analisis_validacion(modelo, configuracion, resultados_benchmarking, id_sesion, usuario)

    # Se dibuja siempre desde el estado: volver a la página o tocar otro control no recalcula
    guardado = estado.validacion_cruzada.get(modelo.get('nombre'))
    if guardado:
        from .visualizacion import mostrar_resultados_analisis
        mostrar_resultados_analisis(
            guardado['resultados'], guardado['modelo'], resultados_benchmarking, guardado['recomendaciones']
        )


def realizar_analisis_validacion(modelo, config, resultados_benchmarking, id_sesion: str, usuario: str):
    """Realiza el análisis completo de validación usando la lógica de negocio."""
    try:
        with barra_de_progreso("Preparando la validación cruzada...") as al_avanzar:
            
            # Usar la función de lógica de negocio del módulo de modelos
            resultados_curvas = generar_analisis_completo_validacion_cruzada(
                modelo, resultados_benchmarking, id_sesion, usuario, al_avanzar=al_avanzar,
                cv_folds=config['cv_folds'], n_puntos=config['n_puntos']
            )
            
            if 'error' in resultados_curvas:
                st.error(f"Error al generar curvas de aprendizaje: {resultados_curvas['error']}")
                if 'solucion' in resultados_curvas:
                    st.info(f"**Sugerencia:** {resultados_curvas['solucion']}")
                return
            
            # Agregar las recomendaciones al contexto del modelo para que estén disponibles
            modelo_con_recomendaciones = modelo.copy()
            modelo_con_recomendaciones['recomendaciones'] = resultados_curvas.get('recomendaciones', [])

            recomendaciones = generar_recomendaciones_completas(
                resultados_curvas.get('diagnostico', {}),
                modelo_con_recomendaciones,
                resultados_benchmarking.get('tipo_problema', 'clasificacion'),
                id_sesion,
                usuario,
            )
            if 'error' in recomendaciones:
                st.error(f"{recomendaciones['error']}")
                return

            # Se descarta con el entrenamiento: estos resultados son de esos modelos
            estado.validacion_cruzada = {
                **estado.validacion_cruzada,
                modelo.get('nombre'): {
                    'resultados': resultados_curvas,
                    'modelo': modelo_con_recomendaciones,
                    'recomendaciones': recomendaciones,
                },
            }

    except Exception as e:
        st.error(f"Error durante el análisis: {str(e)}")
        log_audit(
            usuario=usuario,
            accion="ERROR_VALIDACION_CRUZADA",
            entidad="validacion_cruzada_ui",
            id_entidad=modelo.get('nombre', 'N/A'),
            detalles=str(e),
            id_sesion=id_sesion
        )
