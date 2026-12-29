"""Vistas de la página de predicción con datos nuevos."""
from pathlib import Path

import streamlit as st

from src.errores import ErrorDeOperacion
from src.services import prediccion as servicio
from src.state import flujo
from src.state.estado import estado
from src.ui import etiquetas
from src.ui.avisos import mostrar_avisos
from src.ui.evaluacion.carga import asegurar_modelos

_AYUDA = """
### Predecir con datos nuevos

Aplica el modelo elegido a un CSV nuevo y permite descargar el resultado.

**Cómo se tratan los datos:**
- Las columnas se interpretan como al entrenar: mismos tipos, mismo formato de fecha y mismas categorías
- Si falta una columna que el modelo usa, el archivo se rechaza; las que sobran se ignoran
- Una categoría que no estaba al entrenar, un texto en una columna numérica o una fecha ilegible dejan esa fila sin predicción
- Un número o una fecha sin valor se completan con la media del entrenamiento, y la fila queda marcada
- Un valor fuera del rango de entrenamiento se predice y se marca: el modelo no vio casos parecidos

El motivo de cada fila está en la columna «observaciones». Las predicciones no quedan guardadas: hay que descargarlas.
"""


def ayuda() -> None:
    with st.expander("Acerca de esta página", icon=":material/info:", expanded=False):
        st.markdown(_AYUDA)


def modelo(benchmarking: dict, eleccion: dict) -> str:
    nombre = eleccion["modelo_recomendado"]["nombre"]
    st.write(f"**Modelo:** {nombre}")
    st.write(f"**Variable que predice:** {benchmarking['variable_objetivo']} "
             f"({etiquetas.problema(benchmarking['tipo_problema']).lower()})")
    return nombre


def pedir_reentrenar() -> None:
    st.warning(
        "Este entrenamiento es de una versión anterior, que no guardaba cómo se codificaron los datos. "
        "Para predecir con datos nuevos hay que volver a entrenar y elegir el modelo."
    )
    if st.button("Ir a Entrenar modelos", icon=":material/model_training:"):
        st.switch_page(flujo.paso("entrenar").pagina)


def columnas_necesarias(benchmarking: dict) -> None:
    st.subheader(":material/view_column: Columnas que necesita el archivo")
    necesarias = servicio.columnas_necesarias(benchmarking)
    st.dataframe(
        {"Columna": list(necesarias), "Contenido": list(necesarias.values())},
        hide_index=True, alt="Columnas que tiene que traer el CSV y qué se espera en cada una",
    )
    st.caption("Las columnas creadas con «Extraer variables» en Validar datos también tienen que estar en el archivo.")


def subir(benchmarking: dict, nombre_modelo: str) -> None:
    st.subheader(":material/upload_file: Datos nuevos")
    archivo = st.file_uploader("Archivo CSV con los datos nuevos", type=["csv"], key="csv_a_predecir")
    if st.button("Predecir", icon=":material/play_arrow:", type="primary", disabled=archivo is None):
        estado.predicciones = None  # si falla, que no quede a la vista el resultado de otro archivo
        with st.spinner("Calculando predicciones..."):
            try:
                estado.predicciones = servicio.predecir(
                    archivo, asegurar_modelos(benchmarking), nombre_modelo, estado.usuario, estado.sesion
                )
            except ErrorDeOperacion as e:  # el servicio ya lo auditó
                # Como aviso y no con st.error: app.py redibuja al cambiar el menú y lo borraría
                estado.guardar_aviso("prediccion", "error", str(e))
    mostrar_avisos("prediccion")


def resultado() -> None:
    """Las últimas predicciones; se dibujan desde el estado, sin volver a calcular."""
    vista = estado.predicciones
    if not vista:
        return
    st.subheader(":material/online_prediction: Predicciones")
    st.write(f"**Archivo:** {vista['archivo']} · **Modelo:** {vista['modelo']}")
    col1, col2, col3 = st.columns(3)
    col1.metric("Filas con predicción", f"{vista['predichas']} de {vista['filas']}")
    col2.metric("Con observaciones", vista["marcadas"])
    col3.metric("Sin predicción", vista["filas"] - vista["predichas"])
    for aviso in vista["avisos"]:
        st.info(aviso)
    if vista["predichas"] < vista["filas"]:
        st.warning("Hay filas sin predicción. El motivo está en la columna de observaciones.")

    columnas = vista["columnas"]
    formato = {}
    if "probabilidad" in columnas:
        formato[columnas["probabilidad"]] = st.column_config.NumberColumn(
            format="percent", help="La que el modelo asigna a la clase que predijo"
        )
    # Las columnas nuevas primero: en un archivo ancho quedarían fuera de la vista
    tabla = vista["tabla"]
    nuevas = list(columnas.values())
    st.dataframe(
        tabla[nuevas + [c for c in tabla.columns if c not in nuevas]],
        column_config=formato, hide_index=True, alt="Predicción de cada fila del archivo, con sus observaciones",
    )
    st.download_button(
        "Descargar predicciones (CSV)", data=lambda: servicio.a_csv(tabla),
        file_name=f"predicciones_{Path(vista['archivo']).stem}.csv", mime="text/csv",
        icon=":material/download:", on_click="ignore",
    )
