"""Que haya un benchmarking con sus modelos cargados antes de evaluar."""
import streamlit as st

from src.modelos import tablas
from src.services import evaluacion
from src.state.estado import estado


def asegurar_modelos(resultados: dict) -> dict:
    resultados, cargados = evaluacion.cargar_modelos(resultados, estado.usuario, estado.sesion)
    if cargados:
        estado.resultados_benchmarking = resultados
    return resultados


def sin_resultados() -> None:
    st.warning("No hay resultados de benchmarking disponibles.")
    st.info("Primero hay que entrenar los modelos (paso «Entrenar modelos»).")
    try:
        previos = evaluacion.benchmarkings_anteriores(estado.usuario_id, estado.usuario, estado.sesion)
    except Exception as e:  # el evaluador ya lo auditó
        st.error(f"Error al cargar benchmarkings anteriores: {e}")
        return
    if not previos:
        st.info("No hay benchmarkings previos disponibles.")
        return

    st.subheader(":material/history: Benchmarkings anteriores")
    tabla = tablas.tabla_benchmarkings(previos)
    st.dataframe(tabla, hide_index=True, alt="Benchmarkings guardados que se pueden cargar")
    elegido = st.selectbox("Benchmarking a cargar:", options=tabla["ID"].tolist())
    if st.button("Cargar benchmarking seleccionado"):
        _abrir(elegido)


def _abrir(id_benchmarking) -> None:
    try:
        resultados = evaluacion.abrir_benchmarking(id_benchmarking, estado.usuario, estado.sesion)
    except Exception as e:  # el servicio ya lo auditó
        st.error(f"Error al cargar benchmarking: {e}")
        return
    if not resultados:
        st.error("No se pudo cargar el benchmarking seleccionado.")
        return
    estado.resultados_benchmarking = resultados
    st.rerun()
