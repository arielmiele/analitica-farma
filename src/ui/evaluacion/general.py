"""Lo común a clasificación y regresión: modelo elegido, métricas, requisitos e historial."""
import io

import streamlit as st

from src.modelos import tablas
from src.modelos.evaluador import diagnosticar_visualizaciones
from src.services import evaluacion
from src.state.estado import estado
from src.ui.graficos import mostrar_figura

_AYUDA = """
### Evaluación Detallada de Modelos

Esta página permite analizar en profundidad los modelos entrenados en el benchmarking.

**Funcionalidades:**
- Selección del modelo a evaluar
- Visualización detallada de métricas
- Análisis de validación cruzada
- Comparación con el modelo de referencia
- **Visualizaciones avanzadas:**
  - Matrices de confusión
  - Curvas ROC y Precision-Recall
  - Gráficos de residuos y distribuciones
  - Comparativas entre modelos

Seleccione un modelo de la lista para ver su evaluación detallada.
"""


def ayuda() -> None:
    with st.expander("ℹ️ Acerca de esta página", expanded=False):
        st.markdown(_AYUDA)


def elegir_modelo(resultados: dict) -> dict:
    modelos = {m["nombre"]: m for m in resultados["modelos_exitosos"]}
    # Vienen ordenados: el primero es el mejor
    nombre = st.selectbox("Seleccione un modelo para evaluar:", options=list(modelos), index=0)
    return modelos[nombre]


def informacion(resultados: dict, modelo: dict) -> None:
    st.subheader(f"📝 Información general: {modelo['nombre']}")
    col1, col2 = st.columns(2)
    with col1:
        st.write(f"**Tipo de problema:** {resultados['tipo_problema'].capitalize()}")
        st.write(f"**Variable objetivo:** {resultados['variable_objetivo']}")
        if resultados.get("mejor_modelo") and modelo["nombre"] == resultados["mejor_modelo"]["nombre"]:
            st.success("✅ Este es el mejor modelo según la evaluación.")
    with col2:
        st.write(f"**Tiempo de entrenamiento:** {modelo['tiempo_entrenamiento']:.4f} segundos")
        st.write(f"**Fecha de evaluación:** {resultados['timestamp']}")


def metricas(resultados: dict, modelo: dict) -> None:
    st.subheader("📊 Métricas de rendimiento")
    etiquetas = tablas.metricas_de(resultados["tipo_problema"])
    for columna, (clave, etiqueta) in zip(st.columns(4), etiquetas.items(), strict=True):
        columna.metric(etiqueta, f"{modelo['metricas'].get(clave, 0):.4f}")
    st.subheader("🔄 Validación cruzada")
    st.write(f"**Score CV (promedio):** {modelo['metricas'].get('cv_score_media', 0):.4f}")
    st.write(f"**Desviación estándar CV:** {modelo['metricas'].get('cv_score_std', 0):.4f}")


def requisitos(resultados: dict, modelo: dict) -> None:
    st.subheader("📈 Visualizaciones avanzadas")
    diagnostico = diagnosticar_visualizaciones(resultados, modelo)
    col1, col2 = st.columns([1, 2])
    with col1:
        if diagnostico["puede_visualizar"]:
            st.success("✅ Todos los requisitos para visualizaciones avanzadas están disponibles")
        else:
            st.warning("⚠️ Hay limitaciones para las visualizaciones avanzadas")
    with col2:
        for clave, si, no in [
            ("datos_prueba", "Datos de prueba disponibles", "Datos de prueba no disponibles"),
            ("modelo_objeto", "Objeto del modelo disponible", "Objeto del modelo no disponible"),
            ("metricas", "Métricas completas disponibles", "Métricas incompletas"),
        ]:
            st.write(f"✅ {si}" if diagnostico["requisitos"].get(clave) else f"❌ {no}")
    if diagnostico["recomendaciones"]:
        with st.expander("📋 Recomendaciones para mejorar visualizaciones", expanded=True):
            for recomendacion in diagnostico["recomendaciones"]:
                st.info(recomendacion)


def datos_para_graficar(resultados: dict, modelo: dict) -> dict | None:
    """Predicciones del modelo sobre los datos de prueba; si no se pueden tener, avisa por qué."""
    if "X_test" not in resultados or "y_test" not in resultados:
        st.info("""
        ⚠️ No hay datos suficientes para generar visualizaciones avanzadas.
        Esto puede deberse a que el modelo fue cargado desde un benchmarking anterior
        que no guardó todos los datos necesarios.

        Intente ejecutar un nuevo benchmarking para acceder a todas las funcionalidades.
        """)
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


def mostrar_y_descargar(figura, etiqueta: str, archivo: str) -> None:
    mostrar_figura(figura)
    imagen = io.BytesIO()
    figura.savefig(imagen, format="png", dpi=120)
    st.download_button(label=etiqueta, data=imagen.getvalue(), file_name=archivo, mime="image/png")


def modelos_elegidos(resultados: dict, actual: str) -> dict | None:
    """Los modelos a comparar, o None (avisando) si no hay ninguno."""
    st.write("Seleccione modelos para comparar:")
    nombres = st.multiselect(
        "Modelos a comparar:",
        options=[m["nombre"] for m in resultados["modelos_exitosos"]],
        default=[actual],
    )
    if not nombres:
        st.info("Seleccione al menos un modelo para comparar.")
        return None
    modelos = evaluacion.modelos_a_comparar(resultados, nombres)
    if not modelos:
        st.warning("No se pudieron cargar los modelos seleccionados para la comparación.")
        return None
    return modelos


def historial() -> None:
    st.markdown("---")
    with st.expander("📜 Historial de ejecuciones", expanded=False):
        try:
            filas = evaluacion.historial_ejecuciones(estado.usuario_id)
        except Exception as e:  # es información secundaria: el resto de la página sirve igual
            st.warning(f"No se pudo cargar el historial: {e}")
            return
        if filas:
            st.dataframe(tablas.tabla_historial(filas), use_container_width=True, hide_index=True)
        else:
            st.info("No hay ejecuciones registradas aún.")


def proximos_pasos() -> None:
    st.subheader("⏩ Próximos pasos")
    destinos = [
        ("🔙 Volver a Entrenar Modelos", "05_Entrenar_Modelos"),
        ("🧠 Validación Cruzada", "07_Validacion_Cruzada"),
        ("👑 Recomendar Modelo", "08_Recomendar_Modelo"),
    ]
    for columna, (etiqueta, pagina) in zip(st.columns(3), destinos, strict=True):
        with columna:
            if st.button(etiqueta, use_container_width=True):
                st.switch_page(f"pages/Machine Learning/{pagina}.py")
