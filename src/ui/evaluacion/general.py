"""Lo común a clasificación y regresión: modelo elegido, métricas e historial."""
import streamlit as st

from src.config.fechas import legible
from src.modelos import criterios, tablas
from src.services import evaluacion
from src.state.estado import estado
from src.ui import etiquetas

_AYUDA = """
### Evaluar modelos

Análisis en detalle de los modelos entrenados.

**Qué muestra:**
- Las métricas del modelo elegido con los datos de prueba y su validación cruzada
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
    es_el_mejor = resultados.get("mejor_modelo") and modelo["nombre"] == resultados["mejor_modelo"]["nombre"]
    if es_el_mejor:
        st.success(f"Es el mejor modelo: se eligió por {criterios.nombre_de_la_regla(resultados)}.")
    st.caption(
        f"{etiquetas.problema(resultados['tipo_problema'])} · objetivo: {resultados['variable_objetivo']} · "
        f"entrenado el {legible(resultados['timestamp'])} en {modelo['tiempo_entrenamiento']:.4f} segundos"
    )


def metricas(resultados: dict, modelo: dict) -> None:
    """Las de prueba y, al final, el puntaje de validación cruzada con el que se ordena."""
    st.subheader(":material/speed: Métricas")
    de_prueba = tablas.metricas_de(resultados)
    *columnas, ultima = st.columns([1] * len(de_prueba) + [2])
    for columna, (clave, etiqueta) in zip(columnas, de_prueba.items(), strict=True):
        columna.metric(etiqueta, f"{modelo['metricas'].get(clave, 0):.4f}")
    metrica = criterios.metrica_del_entrenamiento(resultados)
    ultima.metric(criterios.en_validacion_cruzada(metrica), tablas.puntaje_cv(modelo, metrica, resultados))
    st.caption("Las primeras son con los datos de prueba; la validación cruzada (media ± desviación), con los de entrenamiento.")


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
