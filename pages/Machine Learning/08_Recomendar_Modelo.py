"""
Página para recomendar y seleccionar el mejor modelo de machine learning.
"""
import streamlit as st

from src.state.estado import estado
from src.ui import recomendacion as vistas
from src.ui.avisos import mostrar_avisos
from src.ui.flujo import abrir_paso, cerrar_paso


def main():
    abrir_paso("recomendar")

    resultados = estado.resultados_benchmarking

    vistas.ayuda()
    mostrar_avisos("seleccion")
    criterio = vistas.elegir_criterio(resultados["tipo_problema"])
    if st.button("Obtener recomendación", icon=":material/search:", type="primary"):
        vistas.pedir(criterio, resultados)
    elif estado.modelo_recomendado:
        st.info("Mostrando la última recomendación realizada.")
        vistas.mostrar(estado.modelo_recomendado, resultados)
    else:
        vistas.mejor_del_benchmarking(resultados)
    cerrar_paso("recomendar")


if __name__ == "__main__":
    main()
