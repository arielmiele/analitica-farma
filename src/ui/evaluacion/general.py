"""Lo común a clasificación y regresión: modelo elegido, métricas, requisitos e historial."""
import io

import streamlit as st

from src.modelos import criterios, tablas
from src.modelos.evaluador import diagnosticar_visualizaciones
from src.services import evaluacion
from src.state.estado import estado
from src.ui import etiquetas
from src.ui.graficos import mostrar_figura

_AYUDA = """
### Evaluar modelos

Análisis en detalle de los modelos entrenados.

**Qué muestra:**
- Las métricas del modelo elegido con los datos de prueba
- La validación cruzada de ese modelo
- Matrices de confusión, curvas ROC y Precision-Recall (clasificación)
- Gráficos de residuos y distribuciones (regresión)
- Comparaciones entre modelos

Elegir un modelo de la lista para ver su evaluación.
"""


def ayuda() -> None:
    with st.expander("Acerca de esta página", icon=":material/info:", expanded=False):
        st.markdown(_AYUDA)


def elegir_modelo(resultados: dict) -> dict:
    modelos = {m["nombre"]: m for m in resultados["modelos_exitosos"]}
    # Vienen ordenados: el primero es el mejor, salvo que ninguno tenga puntaje
    nombre = st.selectbox(
        "Modelo a evaluar:", options=list(modelos), index=0, key="modelo_a_evaluar", persist_state="session"
    )
    return modelos[nombre]


def informacion(resultados: dict, modelo: dict) -> None:
    st.subheader(f":material/description: Información general: {modelo['nombre']}")
    col1, col2 = st.columns(2)
    with col1:
        st.write(f"**Tipo de problema:** {etiquetas.problema(resultados['tipo_problema'])}")
        st.write(f"**Variable objetivo:** {resultados['variable_objetivo']}")
        if resultados.get("mejor_modelo") and modelo["nombre"] == resultados["mejor_modelo"]["nombre"]:
            st.success(f"Este es el mejor modelo. Se eligió por {criterios.nombre_de_la_regla(resultados)}.")
    with col2:
        st.write(f"**Tiempo de entrenamiento:** {modelo['tiempo_entrenamiento']:.4f} segundos")
        st.write(f"**Fecha de evaluación:** {resultados['timestamp']}")


def metricas(resultados: dict, modelo: dict) -> None:
    st.subheader(":material/speed: Métricas con los datos de prueba")
    etiquetas = tablas.metricas_de(resultados)
    for columna, (clave, etiqueta) in zip(st.columns(4), etiquetas.items(), strict=True):
        columna.metric(etiqueta, f"{modelo['metricas'].get(clave, 0):.4f}")
    st.subheader(":material/sync: Validación cruzada")
    metrica = criterios.metrica_del_entrenamiento(resultados)
    st.write(f"**{criterios.etiqueta(metrica)} (media ± desviación):** {tablas.puntaje_cv(modelo, metrica, resultados)}")


def requisitos(resultados: dict, modelo: dict) -> None:
    st.subheader(":material/bar_chart: Visualizaciones avanzadas")
    diagnostico = diagnosticar_visualizaciones(resultados, modelo)
    col1, col2 = st.columns([1, 2])
    with col1:
        if diagnostico["puede_visualizar"]:
            st.success("Todos los requisitos para visualizaciones avanzadas están disponibles")
        else:
            st.warning("Hay limitaciones para las visualizaciones avanzadas")
    with col2:
        for clave, si, no in [
            ("datos_prueba", "Datos de prueba disponibles", "Datos de prueba no disponibles"),
            ("modelo_objeto", "Objeto del modelo disponible", "Objeto del modelo no disponible"),
            ("metricas", "Métricas completas disponibles", "Métricas incompletas"),
        ]:
            st.write(f":material/check: {si}" if diagnostico["requisitos"].get(clave) else f":material/close: {no}")
    if diagnostico["recomendaciones"]:
        with st.expander("Recomendaciones para mejorar visualizaciones", icon=":material/checklist:", expanded=True):
            for recomendacion in diagnostico["recomendaciones"]:
                st.info(recomendacion)


def datos_para_graficar(resultados: dict, modelo: dict) -> dict | None:
    """Predicciones del modelo sobre los datos de prueba; si no se pueden tener, avisa por qué."""
    if "X_test" not in resultados or "y_test" not in resultados:
        st.info(
            "No hay datos suficientes para generar visualizaciones avanzadas. Probablemente el modelo viene de "
            "un entrenamiento anterior que no guardó todo lo necesario: entrenar de nuevo permite usar todas las funciones."
        )
        return None
    try:
        datos = evaluacion.datos_de_prueba(resultados, modelo)
    except Exception as e:
        informar_error("ERROR_VISUALIZACION", modelo, "Error al generar visualizaciones", e)
        return None
    if datos is None:
        st.warning("El modelo no está disponible para generar predicciones: no se muestran gráficos.")
    return datos


def informar_error(accion: str, modelo: dict, mensaje: str, error: Exception) -> None:
    st.error(f"{mensaje}: {error}")
    evaluacion.registrar_error(
        accion, modelo["nombre"], f"{mensaje}: {error}", estado.usuario, estado.sesion
    )


def mostrar_y_descargar(figura, etiqueta: str, archivo: str, *, alt: str) -> None:
    mostrar_figura(figura, alt=alt)
    imagen = io.BytesIO()
    figura.savefig(imagen, format="png", dpi=120)
    st.download_button(label=etiqueta, data=imagen.getvalue(), file_name=archivo, mime="image/png")


def modelos_elegidos(resultados: dict, actual: str) -> dict | None:
    """Los modelos a comparar, o None (avisando) si no hay ninguno."""
    nombres = st.multiselect(
        "Modelos a comparar:",
        options=[m["nombre"] for m in resultados["modelos_exitosos"]],
        default=[actual],
        key=f"modelos_a_comparar_{actual}",  # al evaluar otro modelo, vuelve a proponer ese
        persist_state="session",
    )
    if not nombres:
        st.info("Seleccionar al menos un modelo para comparar.")
        return None
    modelos = evaluacion.modelos_a_comparar(resultados, nombres)
    if not modelos:
        st.warning("No se pudieron cargar los modelos seleccionados para la comparación.")
        return None
    return modelos


def historial() -> None:
    st.markdown("---")
    with st.expander("Historial de ejecuciones", icon=":material/history:", expanded=False):
        try:
            filas = evaluacion.historial_ejecuciones(estado.usuario_id)
        except Exception as e:  # es información secundaria: el resto de la página sirve igual
            st.warning(f"No se pudo cargar el historial: {e}")
            return
        if filas:
            st.dataframe(
                tablas.tabla_historial(filas), width="stretch", hide_index=True,
                alt="Entrenamientos anteriores y su mejor modelo",
            )
        else:
            st.info("No hay ejecuciones registradas aún.")
