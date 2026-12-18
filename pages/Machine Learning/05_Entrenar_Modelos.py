"""
Página para entrenar y comparar múltiples modelos de machine learning.
"""
import streamlit as st

from src.state.estado import estado
from src.ui import entrenamiento as vistas


def main():
    st.title("🤖 Evaluación de Modelos de Machine Learning")
    vistas.estadisticas()

    df = estado.df
    if df is None:
        st.warning("⚠️ No hay datos cargados. Por favor, cargue un conjunto de datos primero.")
        st.info("👈 Vaya a la sección 'Cargar Datos' en el menú lateral.")
        return

    vistas.ayuda()
    objetivo, tipo_problema = vistas.configuracion(df)
    test_size, metrica_cv = vistas.opciones_avanzadas()
    vistas.aviso_predictoras_cambiadas()
    vistas.boton_iniciar(df, objetivo, tipo_problema, test_size, metrica_cv)

    plan = estado.datos_pre_entrenamiento
    if estado.paso_entrenamiento == "configurar_fechas" and plan:
        vistas.configurar_fechas(df, plan)
    elif estado.paso_entrenamiento == "ejecutar_entrenamiento" and plan:
        vistas.ejecutar(df, plan)
    else:
        vistas.resultados_anteriores()


if __name__ == "__main__":
    main()
