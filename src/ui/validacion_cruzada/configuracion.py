"""
Módulo de configuración para Validación Cruzada - Analítica Farma
Contiene funciones para selección de modelos y configuración de parámetros de validación cruzada.
"""

import streamlit as st
from src.modelos.entrenador import METRICAS_CV_CLASIFICACION
from src.state.estado import estado
from src.ui import etiquetas

# Instancia del gestor de sesión


def seleccionar_modelo():
    """Permite seleccionar un modelo para análisis."""
    resultados_benchmarking = estado.resultados_benchmarking
    
    if not resultados_benchmarking or not resultados_benchmarking.get('modelos_exitosos'):
        st.warning("No hay modelos entrenados disponibles para análisis.")
        st.info("Primero hay que entrenar los modelos (paso «Entrenar modelos»).")
        
        with st.expander("Requisitos para usar esta página", icon=":material/checklist:", expanded=True):
            st.markdown("""
            ### Para utilizar esta funcionalidad necesita:
            
            1. **✅ Datos cargados**: Un dataset CSV válido cargado en la aplicación
            2. **✅ Modelos entrenados**: Al menos un benchmarking ejecutado exitosamente
            3. **✅ Objetos modelo**: Los modelos deben estar disponibles para re-entrenamiento
            
            ### Una vez cumplidos los requisitos, podrá:
            
            - 📈 **Generar curvas de aprendizaje** interactivas
            - 🔍 **Detectar automáticamente** problemas de overfitting/underfitting
            - 💡 **Recibir recomendaciones** personalizadas para mejorar sus modelos
            - 📊 **Comparar** el comportamiento de diferentes algoritmos
            - 📝 **Documentar** los resultados para cumplimiento regulatorio
            """)
        
        return None, None
    
    # Mostrar información del benchmarking actual
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader(":material/checklist: Selección de Modelo para Análisis")
        
        modelos_disponibles = resultados_benchmarking['modelos_exitosos']
        nombres_modelos = [modelo['nombre'] for modelo in modelos_disponibles]
        
        modelo_seleccionado = st.selectbox(
            "**Modelo a analizar:**",
            options=nombres_modelos,
            help="Elija el modelo que desea analizar en profundidad",
            key="modelo_a_analizar", persist_state="session",
        )
        
        # Encontrar el modelo completo
        modelo = None
        for m in modelos_disponibles:
            if m['nombre'] == modelo_seleccionado:
                modelo = m
                break
    
    with col2:
        st.subheader(":material/info: Información del Benchmarking")
        st.write(f"**Tipo de problema:** {etiquetas.problema(resultados_benchmarking.get('tipo_problema'))}")
        st.write(f"**Variable objetivo:** {resultados_benchmarking.get('variable_objetivo', 'N/A')}")
        st.write(f"**Modelos exitosos:** {len(modelos_disponibles)}")
        st.write(f"**Fecha:** {resultados_benchmarking.get('timestamp', 'N/A')}")
    
    return modelo, resultados_benchmarking


def configurar_validacion(resultados_benchmarking: dict) -> dict:
    """Configura los parámetros para la validación cruzada."""
    st.subheader(":material/settings: Configuración de Validación Cruzada")
    
    col1, col2 = st.columns(2)
    
    with col1:
        cv_folds = st.slider(
            "**Número de folds para CV:**", 
            min_value=3, max_value=10, value=5,
            help="Más folds = mayor precisión pero más tiempo de cómputo",
            key="cv_folds", persist_state="session"
        )
    
    with col2:
        n_puntos = st.slider(
            "**Puntos en curva de aprendizaje:**", 
            min_value=5, max_value=20, value=10,
            help="Más puntos = curva más suave pero mayor tiempo de cómputo",
            key="cv_puntos", persist_state="session"
        )

    if resultados_benchmarking.get('tipo_problema') == 'regresion':
        metrica = "R²"
    else:  # los benchmarkings anteriores no guardaban la métrica: usaban accuracy
        metrica = METRICAS_CV_CLASIFICACION.get(resultados_benchmarking.get('metrica_cv'), "Accuracy")
    st.caption(f"Métrica: {metrica}, la del entrenamiento.")
    
    return {'cv_folds': cv_folds, 'n_puntos': n_puntos}
