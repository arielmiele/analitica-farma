"""Que haya un benchmarking con sus modelos cargados antes de evaluar."""
import streamlit as st

from src.modelos import tablas
from src.services import evaluacion
from src.state.estado import estado


def _hay_modelos_sin_cargar(resultados: dict) -> bool:
    return any("error_carga" in modelo for modelo in resultados.get("modelos_exitosos", []))


def asegurar_modelos(resultados: dict) -> dict:
    resultados, cargados = evaluacion.cargar_modelos(resultados, estado.usuario, estado.sesion)
    if cargados:
        estado.resultados_benchmarking = resultados
        if not _hay_modelos_sin_cargar(resultados):
            st.success("✅ Modelos deserializados automáticamente")
    with st.expander("📋 Diagnóstico de modelos", expanded=False):
        st.info("Si los objetos modelo no están disponibles, intente ejecutar un nuevo benchmarking o cargar uno existente.")
    return resultados


def sin_resultados() -> None:
    st.warning("⚠️ No hay resultados de benchmarking disponibles.")
    st.info("👈 Vaya a la sección 'Entrenar Modelos' para ejecutar un benchmarking primero.")
    try:
        previos = evaluacion.benchmarkings_anteriores(estado.usuario_id, estado.usuario, estado.sesion)
    except Exception as e:  # el evaluador ya lo auditó
        st.error(f"Error al cargar benchmarkings anteriores: {e}")
        return
    if not previos:
        st.info("No hay benchmarkings previos disponibles.")
        return

    st.subheader("📜 Benchmarkings anteriores")
    tabla = tablas.tabla_benchmarkings(previos)
    st.dataframe(tabla)
    elegido = st.selectbox("Seleccione un benchmarking para cargar:", options=tabla["ID"].tolist())
    if st.button("Cargar benchmarking seleccionado"):
        _abrir(elegido)


def _abrir(id_benchmarking) -> None:
    try:
        resultados = evaluacion.abrir_benchmarking(id_benchmarking, estado.usuario, estado.sesion)
    except Exception as e:  # el servicio ya lo auditó
        st.error(f"❌ Error al cargar benchmarking: {e}")
        return
    if not resultados:
        st.error("❌ No se pudo cargar el benchmarking seleccionado.")
        return
    estado.resultados_benchmarking = resultados
    st.rerun()
