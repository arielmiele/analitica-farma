import streamlit as st
from src.reportes.generador import generar_reporte_completo, guardar_reporte_local
from src.audit.logger import log_audit
from src.state import flujo
from src.state.estado import estado
from src.ui.flujo import abrir_paso, cerrar_paso

abrir_paso("reporte")
st.markdown("""
El PDF reúne los resultados, gráficos y recomendaciones del análisis, con estas secciones:
""")

# Recuperar datos de la sesión
usuario = estado.usuario
id_sesion = estado.sesion
calidad_datos = estado.calidad_datos
benchmarking = estado.resultados_benchmarking
modelo_seleccionado = estado.modelo_final
interpretabilidad = estado.interpretabilidad
nombre_dataset = estado.filename

# Se puede generar aunque falte algo: la sección sale con un mensaje
sin_datos = {}  # {sección: paso donde se completa}
if not calidad_datos:
    calidad_datos = {"mensaje": "No existen datos de calidad para esta sesión."}
    sin_datos["Calidad de datos"] = "analizar"
if not benchmarking:
    benchmarking = {"mensaje": "No existen resultados de benchmarking para esta sesión."}
    sin_datos["Modelos evaluados"] = sin_datos["Ficha de reproducibilidad"] = "entrenar"
if not modelo_seleccionado or not isinstance(modelo_seleccionado, dict):
    modelo_seleccionado = {"mensaje": "No existe modelo seleccionado para esta sesión."}
    sin_datos["Modelo seleccionado"] = "recomendar"
if not interpretabilidad:
    interpretabilidad = {"mensaje": "No existen resultados de interpretabilidad para esta sesión."}
    sin_datos["Interpretabilidad (SHAP)"] = "explicar"
if not nombre_dataset:
    nombre_dataset = "sin nombre"  # también forma parte del nombre del PDF

# En el orden del PDF (src/reportes/generador.py)
_SECCIONES = (
    "Calidad de datos", "Modelos evaluados", "Modelo seleccionado", "Interpretabilidad (SHAP)",
    "Conclusiones y recomendaciones", "Ficha de reproducibilidad",
)


def _renglon(seccion):
    if seccion not in sin_datos:
        return f":material/check_circle: {seccion}"
    paso = flujo.paso(sin_datos[seccion])
    return f":material/do_not_disturb_on: {seccion} — sin datos (paso {flujo.numero(paso.id)}, {paso.titulo})"


st.markdown("  \n".join(_renglon(seccion) for seccion in _SECCIONES))


def _generar():
    with st.spinner("Generando reporte PDF..."):
        try:
            resultado = generar_reporte_completo(
                calidad_datos=calidad_datos,
                benchmarking=benchmarking,
                modelo_seleccionado=modelo_seleccionado,
                interpretabilidad=interpretabilidad,
                nombre_dataset=nombre_dataset,
                usuario=usuario,
                id_sesion=id_sesion,
            )
            log_audit(
                usuario=usuario,
                accion="GENERAR_REPORTE",
                entidad="reporte_completo",
                id_entidad=nombre_dataset,
                detalles=f"Reporte generado y listo para descarga. Sesión: {id_sesion}",
                id_sesion=id_sesion
            )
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
                    id_benchmarking=benchmarking.get('id'),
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
                    detalles=f"Error al guardar reporte: {str(e)}",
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


# Botón para generar y descargar el reporte
if estado.reporte_generado and estado.resultado_reporte:
    resultado = estado.resultado_reporte
    error_guardar = estado.error_guardar
    if error_guardar:
        st.warning(f"No se pudo almacenar el reporte. El PDF se generó correctamente y se puede descargar. Detalle: {error_guardar}")
    st.success("Reporte generado correctamente. Se puede descargar a continuación.")
    st.download_button(
        label="Descargar reporte PDF",
        data=resultado['pdf_bytes'],
        file_name=resultado['nombre_archivo'],
        mime="application/pdf",
        type="primary",
        icon=":material/download:",
        width="stretch"
    )
    # Si falla, el PDF anterior sigue disponible
    if st.button("Volver a generar el reporte", width="stretch"):
        _generar()
elif st.button("Generar y descargar reporte completo", icon=":material/description:", width="stretch"):
    _generar()

cerrar_paso("reporte")