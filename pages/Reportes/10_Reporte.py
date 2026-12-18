import streamlit as st
from src.reportes.generador import generar_reporte_completo, guardar_reporte_local
from src.state.session_manager import SessionManager
from src.audit.logger import log_audit
from src.state.estado import estado

st.title("Reporte Completo de Análisis")
st.markdown("""
Esta sección permite generar y descargar un reporte PDF con todos los resultados, gráficos y recomendaciones del análisis realizado.
El reporte incluye: calidad de datos, transformaciones aplicadas, modelos evaluados, modelo seleccionado e interpretabilidad.
""")

# Recuperar datos de la sesión
usuario = estado.usuario
id_sesion = estado.sesion
calidad_datos = estado.calidad_datos
benchmarking = estado.resultados_benchmarking
modelo_seleccionado = estado.modelo_recomendado
interpretabilidad = estado.interpretabilidad
nombre_dataset = estado.filename

# Validación flexible: si falta algún dato, se avisa pero se permite generar el reporte
faltantes = []
if not calidad_datos:
    calidad_datos = {"mensaje": "No existen datos de calidad para esta sesión."}
    faltantes.append("Calidad de datos")
if not benchmarking:
    benchmarking = {"mensaje": "No existen resultados de benchmarking para esta sesión."}
    faltantes.append("Benchmarking de modelos")
if not modelo_seleccionado or not isinstance(modelo_seleccionado, dict):
    modelo_seleccionado = {"mensaje": "No existe modelo seleccionado para esta sesión."}
    faltantes.append("Modelo seleccionado")
if not interpretabilidad:
    interpretabilidad = {"mensaje": "No existen resultados de interpretabilidad para esta sesión."}
    faltantes.append("Interpretabilidad")
if not nombre_dataset:
    nombre_dataset = "sin nombre"  # también forma parte del nombre del PDF
    faltantes.append("Nombre de dataset")

if faltantes:
    st.warning(f"El reporte se generará, pero faltan las siguientes secciones: {', '.join(faltantes)}. Se incluirá un mensaje en cada sección ausente.")

# Botón para generar y descargar el reporte
if estado.reporte_generado and estado.resultado_reporte:
    resultado = estado.resultado_reporte
    id_reporte = estado.id_reporte
    error_guardar = estado.error_guardar
    if id_reporte:
        st.info(f"Reporte almacenado localmente con ID: {id_reporte}")
    if error_guardar:
        st.warning(f"No se pudo almacenar el reporte. El PDF se generó correctamente y podés descargarlo. Detalle: {error_guardar}")
    st.success("Reporte generado correctamente. Descárgalo a continuación.")
    st.download_button(
        label="Descargar reporte PDF",
        data=resultado['pdf_bytes'],
        file_name=resultado['nombre_archivo'],
        mime="application/pdf",
        use_container_width=True
    )
    st.markdown("---")
    st.info("""
    ¡Gracias por utilizar la aplicación de Analítica Farma!
    Si tienes sugerencias o necesitas soporte, contacta al equipo de datos industriales.
    """)
    if st.button("🔒 Cerrar sesión y salir", use_container_width=True):
        SessionManager.logout()
        st.success("Sesión finalizada correctamente. Puedes cerrar la ventana o volver a la pantalla de inicio.")
        st.rerun()
else:
    if st.button("📄 Generar y descargar reporte completo", use_container_width=True):
        with st.spinner("Generando reporte PDF..."):
            try:
                resultado = generar_reporte_completo(
                    calidad_datos=calidad_datos,
                    benchmarking=benchmarking,
                    modelo_seleccionado=modelo_seleccionado,
                    interpretabilidad=interpretabilidad,
                    nombre_dataset=nombre_dataset,
                    usuario=usuario
                )
                log_audit(
                    usuario=usuario,
                    accion="GENERAR_REPORTE",
                    entidad="reporte_completo",
                    id_entidad=nombre_dataset,
                    detalles=f"Reporte generado y listo para descarga. Sesión: {id_sesion}",
                    id_sesion=id_sesion
                )
                # Guardar el reporte localmente
                id_reporte = None
                error_guardar = None
                try:
                    resultados_reporte = {
                        'calidad_datos': calidad_datos,
                        'benchmarking': benchmarking,
                        'modelo_seleccionado': modelo_seleccionado,
                        'interpretabilidad': interpretabilidad,
                        'nombre_dataset': nombre_dataset,
                        'usuario': usuario,
                    }
                    id_reporte = guardar_reporte_local(
                        nombre_archivo=resultado['nombre_archivo'],
                        tipo='PDF',
                        usuario=usuario,
                        id_modelo=modelo_seleccionado.get('id_modelo', '') if isinstance(modelo_seleccionado, dict) else '',
                        id_dataset=nombre_dataset,
                        resultados=resultados_reporte,
                        id_sesion=id_sesion
                    )
                except Exception as e:
                    error_guardar = str(e)
                    log_audit(
                        usuario=usuario,
                        accion="ERROR_GUARDAR_REPORTE",
                        entidad="reporte_completo",
                        id_entidad=nombre_dataset,
                        detalles=f"Error al guardar reporte localmente: {str(e)}",
                        id_sesion=id_sesion
                    )
                estado.reporte_generado = True
                estado.resultado_reporte = resultado
                estado.id_reporte = id_reporte
                estado.error_guardar = error_guardar
                st.rerun()
            except Exception as e:
                st.error(f"Error al generar el reporte: {e}")
                log_audit(
                    usuario=usuario,
                    accion="ERROR_REPORTE",
                    entidad="reporte_completo",
                    id_entidad=nombre_dataset,
                    detalles=f"Error al generar reporte: {str(e)}",
                    id_sesion=id_sesion
                )

# Botón de navegación
st.markdown("---")
if st.button("🔙 Volver a Explicación de Modelo", use_container_width=True):
    st.switch_page("pages/Machine Learning/09_Explicar_Modelo.py")