"""
Página para recomendar y seleccionar el mejor modelo de machine learning.
"""
import streamlit as st

from src.state.estado import estado
from src.ui import recomendacion as vistas


def main():
    st.title("👑 Recomendación de Modelo")

    resultados = estado.resultados_benchmarking
    if not resultados:
        st.warning("⚠️ No hay resultados de benchmarking disponibles.")
        st.info("👈 Vaya a la sección 'Entrenar Modelos' para ejecutar un benchmarking primero.")
        return

    vistas.ayuda()
    criterio = vistas.elegir_criterio(resultados["tipo_problema"])
    if st.button("🔍 Obtener recomendación", type="primary"):
        vistas.pedir(criterio, resultados)
    elif estado.modelo_recomendado:
        st.info("🔍 Mostrando la última recomendación realizada.")
        vistas.mostrar(estado.modelo_recomendado, resultados)
    else:
        vistas.mejor_del_benchmarking(resultados)


if __name__ == "__main__":
    main()
