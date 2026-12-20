"""
Página para evaluar en detalle los resultados de modelos entrenados.
"""
import streamlit as st

from src.services import evaluacion
from src.state.estado import estado
from src.ui.avisos_modelos import mostrar_modelos_con_error
from src.ui.evaluacion import carga, clasificacion, general, regresion


def main():
    st.title("📊 Evaluar modelos")

    resultados = estado.resultados_benchmarking
    if not resultados:
        carga.sin_resultados()
        return
    resultados = carga.asegurar_modelos(resultados)
    mostrar_modelos_con_error(resultados)
    general.ayuda()
    if not resultados.get("modelos_exitosos"):
        st.warning("No hay modelos exitosos para evaluar.")
        return

    modelo = general.elegir_modelo(resultados)
    estado.marcar_visto("evaluar")
    evaluacion.registrar_evaluacion(resultados, modelo["nombre"], estado.usuario, estado.sesion)
    general.informacion(resultados, modelo)
    general.metricas(resultados, modelo)
    vista = clasificacion if resultados["tipo_problema"] == "clasificacion" else regresion
    vista.mostrar(resultados, modelo)
    general.historial()
    general.proximos_pasos()


if __name__ == "__main__":
    main()
