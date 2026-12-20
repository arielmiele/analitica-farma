"""
Página para evaluar en detalle los resultados de modelos entrenados.
"""
import streamlit as st

from src.services import evaluacion
from src.state.estado import estado
from src.ui.avisos_modelos import mostrar_modelos_con_error
from src.ui.flujo import abrir_paso, cerrar_paso
from src.ui.evaluacion import carga, clasificacion, general, regresion


def main():
    # Sin entrenamiento en la sesión, se puede abrir uno anterior (carga.sin_resultados)
    abrir_paso("evaluar", si_falta=carga.sin_resultados)

    resultados = carga.asegurar_modelos(estado.resultados_benchmarking)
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
    cerrar_paso("evaluar")


if __name__ == "__main__":
    main()
