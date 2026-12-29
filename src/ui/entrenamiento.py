"""Vistas de la página de entrenamiento. Solo presentación: el cálculo está en servicios y dominio."""
import streamlit as st

from src.modelos import criterios, graficos_comparacion, preprocesamiento, tablas
from src.services import entrenamiento, recomendacion
from src.state import flujo
from src.state.estado import estado
from src.ui import etiquetas
from src.ui.avisos_modelos import mostrar_entrenamiento_anterior, mostrar_modelos_con_error
from src.ui.graficos import mostrar_figura
from src.ui.progreso import barra_de_progreso

_AYUDA = """
### Entrenar modelos

Entrena y compara automáticamente varios algoritmos de machine learning para encontrar el que mejor se ajusta a los datos.

**Qué hace:**
- Entrena y compara los modelos con un solo clic
- Muestra las métricas de cada uno
- Identifica el mejor por validación cruzada, sin usar los datos de prueba
- Sigue adelante aunque algunos modelos fallen

**Requisitos previos:**
- Haber cargado un dataset
- Haber definido la variable objetivo
- Haber corregido y preparado los datos
"""

_OPCIONES_FECHA = [
    preprocesamiento.FECHAS_CONVERTIR,
    preprocesamiento.FECHAS_ELIMINAR,
    preprocesamiento.FECHAS_MANTENER,
]


# ── Antes de entrenar ────────────────────────────────────────────────────────

def estadisticas() -> None:
    if not estado.resultados_benchmarking:
        return
    with st.expander("Estadísticas de entrenamiento", icon=":material/monitoring:", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"**Total de entrenamientos:** {estado.total_entrenamientos}")
            st.write(f"**Último entrenamiento:** {estado.ultimo_entrenamiento or 'No disponible'}")
        with col2:
            if "id" in estado.resultados_benchmarking:
                st.write(f"**ID del último benchmarking:** {estado.resultados_benchmarking['id']}")


def ayuda() -> None:
    with st.expander("Acerca de esta página", icon=":material/info:", expanded=False):
        st.markdown(_AYUDA)


def configuracion(df):
    """
    Muestra el dataset y la configuración ya confirmada en «Configurar datos», sin volver a pedirla.

    Returns:
        tuple: (variable objetivo, tipo de problema)
    """
    objetivo, tipo = estado.variable_objetivo, estado.tipo_problema
    col1, col2 = st.columns(2)
    with col1:
        st.subheader(":material/dataset: Información del dataset")
        st.write(f"**Filas:** {df.shape[0]}")
        st.write(f"**Columnas:** {df.shape[1]}")
        if st.checkbox("Ver primeras filas del dataset", value=False):
            st.dataframe(df.head(), hide_index=True, alt="Primeras filas del dataset")
    with col2:
        st.subheader(":material/tune: Configuración del modelo")
        st.write(f"**Variable objetivo:** `{objetivo}`")
        st.write(f"**Tipo de problema:** {etiquetas.problema(tipo)}")
        st.write(f"**Variables predictoras:** {len(estado.variables_predictoras)}")
        _distribucion(df[objetivo], objetivo, tipo)
        if st.button("Cambiar la configuración", icon=":material/edit:"):
            st.switch_page(flujo.paso("configurar").pagina)
    return objetivo, tipo


def _distribucion(y, objetivo: str, tipo: str) -> None:
    if tipo == "clasificacion":
        st.write(f"**Clases únicas:** {len(y.unique())}")
        if st.checkbox("Ver distribución de clases", value=False):
            mostrar_figura(
                graficos_comparacion.grafico_clases(y, objetivo), alt=f"Cuántos casos hay de cada clase de {objetivo}"
            )
    else:
        st.write(f"**Rango de valores:** {y.min()} a {y.max()}")
        if st.checkbox("Ver distribución de valores", value=False):
            mostrar_figura(
                graficos_comparacion.grafico_valores(y, objetivo), alt=f"Cómo se distribuyen los valores de {objetivo}"
            )


def opciones_avanzadas():
    """
    Returns:
        tuple: (proporción de test, métrica para elegir el mejor modelo)
    """
    st.subheader(":material/model_training: Entrenar y comparar modelos")
    st.info("**Nota:** el entrenamiento solo corre al pulsar «Iniciar entrenamiento». "
            "Al volver a esta página se muestran los resultados del último entrenamiento, sin volver a entrenar.")
    with st.expander("Opciones avanzadas"):
        test_size = st.slider(
            "Porcentaje de datos para prueba (test):",
            min_value=0.1, max_value=0.5, value=0.2, step=0.05, format="%.2f",
            key="opcion_test_size", persist_state="session",
        )
        metrica_cv = st.selectbox(
            "Métrica para elegir el mejor modelo (clasificación):",
            options=list(criterios.METRICAS_CV_CLASIFICACION),
            format_func=criterios.METRICAS_CV_CLASIFICACION.get,
            key="opcion_metrica_cv",
            persist_state="session",
            help="Los modelos se ordenan por esta métrica en validación cruzada. F1 macro y balanced accuracy pesan igual todas las clases; "
                 "accuracy puede engañar si hay clases desbalanceadas. En regresión se usa R².",
        )
    return test_size, metrica_cv


def aviso_predictoras_cambiadas() -> None:
    benchmarking = estado.resultados_benchmarking
    if not benchmarking or not estado.variables_predictoras:
        return
    entrenadas = set(
        benchmarking.get("predictoras_seleccionadas") or benchmarking.get("columnas_originales", [])
    )
    actuales = set(estado.variables_predictoras)
    if entrenadas and entrenadas != actuales:
        st.warning(
            f"**La selección de predictores cambió desde el último entrenamiento.** "
            f"El modelo entrenado usó {len(entrenadas)} variables; la configuración actual tiene {len(actuales)}. "
            "**Reentrenar los modelos** para que sean consistentes con la nueva selección antes de evaluar o explicar.",
            icon=":material/sync:",
        )


def boton_iniciar(df, objetivo, tipo, test_size, metrica_cv) -> None:
    if not st.button("Iniciar entrenamiento", icon=":material/play_arrow:", type="primary"):
        return
    if not objetivo:
        st.error("Hay que seleccionar una variable objetivo.")
        return
    if not estado.variables_predictoras:
        st.info("No se encontró una selección de predictores previa. Se usarán todas las columnas disponibles.")

    plan = entrenamiento.plan_de_entrenamiento(
        df, estado.variables_predictoras, objetivo, tipo, test_size, metrica_cv
    )
    estado.variables_predictoras = plan["config"]["variables_predictoras"]
    estado.datos_pre_entrenamiento = plan
    estado.paso_entrenamiento = "configurar_fechas" if plan["columnas_fecha"] else "ejecutar_entrenamiento"
    st.rerun()


# ── Pasos del entrenamiento ──────────────────────────────────────────────────

def configurar_fechas(df, plan: dict) -> None:
    st.subheader(":material/calendar_month: Configuración de columnas de fecha")
    st.write("Elegir cómo tratar las columnas de fecha detectadas antes de entrenar.")
    st.caption(f"Columnas detectadas: {', '.join(plan['columnas_fecha'])}")
    opcion = st.radio(
        "¿Cómo tratar las columnas de fecha?", _OPCIONES_FECHA, index=0,
        key="opcion_fechas", persist_state="session",
    )

    X = df[plan["config"]["variables_predictoras"]]
    vista, hecho = preprocesamiento.tratar_fechas(X, plan["columnas_fecha"], opcion)
    for columna, motivo in hecho["errores"].items():
        st.warning(f"No se pudo previsualizar la conversión de '{columna}': {motivo}")
    with st.expander("Vista previa de datos procesados", icon=":material/visibility:", expanded=False):
        st.dataframe(vista.head(), hide_index=True, alt="Primeras filas después de tratar las fechas")
        st.write(f"Columnas originales: {X.shape[1]}")
        st.write(f"Columnas después del procesamiento: {vista.shape[1]}")

    if st.button("Confirmar y continuar con el entrenamiento", icon=":material/check:", type="primary"):
        estado.datos_pre_entrenamiento = {**plan, "opcion_fecha": opcion}
        estado.paso_entrenamiento = "ejecutar_entrenamiento"
        st.rerun()


def ejecutar(df, plan: dict) -> None:
    try:
        with barra_de_progreso("Preparando los datos...") as al_avanzar:
            resultados, fechas = entrenamiento.entrenar(
                df, plan,
                id_usuario=estado.usuario_id or 1,
                usuario=estado.usuario,
                id_sesion=estado.sesion,
                al_avanzar=al_avanzar,
                nombre_dataset=estado.filename,
            )
    except Exception as e:  # el servicio ya lo auditó
        estado.paso_entrenamiento = None  # si no, cada recarga reintentaría
        st.error(f"Error al ejecutar el benchmarking: {e}")
        return
    estado.registrar_resultados(resultados, plan["config"])
    _avisar_fechas(fechas)
    st.success("Entrenamiento completado. Resultados a continuación.")
    resumen(resultados)


def _avisar_fechas(fechas: dict) -> None:
    for columna in fechas["convertidas"]:
        st.info(f"Columna {columna} convertida a componentes numéricos: año, mes, día")
    if fechas["eliminadas"]:
        st.info(f"Columnas eliminadas: {', '.join(fechas['eliminadas'])}")
    for columna, motivo in fechas["errores"].items():
        st.error(f"No se pudo convertir la columna {columna}: {motivo}")


def resultados_anteriores() -> None:
    """Los de la sesión o, si no hay, los últimos que este usuario guardó en la base."""
    if estado.resultados_benchmarking:
        # Los de la base se recuperan y app.py redibuja la página (cambió el progreso): este es el
        # mensaje que queda, así que dice de cuándo son en lugar de si son de esta sesión o de antes
        fecha = estado.resultados_benchmarking.get("timestamp")
        st.success(f"Resultados del entrenamiento del {fecha}." if fecha else "Resultados del último entrenamiento.")
        st.markdown("---")
        resumen(estado.resultados_benchmarking)
        return
    if estado.resultados_descartados:
        return
    try:
        ultimo = entrenamiento.ultimo_benchmarking(estado.usuario_id)
    except Exception as e:  # la página sigue sirviendo para entrenar uno nuevo
        st.warning(f"No se pudo recuperar el último benchmarking: {e}")
        return
    if not ultimo:
        return
    # Uno de otros datos o de otra configuración no sirve para seguir: no cuenta como entrenado
    if entrenamiento.es_de_esta_configuracion(
        ultimo, estado.df, estado.variable_objetivo, estado.tipo_problema, estado.variables_predictoras
    ):
        st.info(
            f"Entrenamiento anterior ({ultimo.get('timestamp', 'sin fecha')}) con esta misma configuración. "
            "Se puede usar o entrenar de nuevo."
        )
        estado.resultados_benchmarking = ultimo
        _recuperar_eleccion(ultimo)
        resumen(ultimo)
    else:
        st.caption("Hay un entrenamiento guardado con otros datos u otra configuración: no se muestra.")


def _recuperar_eleccion(benchmarking: dict) -> None:
    try:
        eleccion = recomendacion.eleccion_guardada(benchmarking, estado.usuario_id or 1)
    except Exception as e:  # el entrenamiento sirve igual: se puede volver a elegir
        st.warning(f"No se pudo recuperar el modelo elegido: {e}")
        return
    if eleccion:
        estado.elegir_modelo(eleccion)


# ── Resultados ───────────────────────────────────────────────────────────────

def resumen(resultados: dict) -> None:
    if not resultados:
        st.warning("No hay resultados disponibles.")
        return
    st.subheader(":material/assessment: Resumen de resultados")
    mostrar_modelos_con_error(resultados)
    mostrar_entrenamiento_anterior(resultados)
    for aviso in resultados.get("avisos", []):
        st.warning(f"{aviso}")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total de modelos evaluados", f"{resultados['total_modelos']}")
    col2.metric("Modelos exitosos", f"{len(resultados['modelos_exitosos'])}")
    col3.metric("Modelos fallidos", f"{len(resultados['modelos_fallidos'])}")

    if resultados["mejor_modelo"]:
        _mejor_modelo(resultados)

    st.subheader(":material/table_view: Comparación de modelos")
    if resultados["modelos_exitosos"]:
        _comparacion(resultados)

    if resultados["modelos_fallidos"]:
        with st.expander("Modelos con errores", icon=":material/warning:"):
            for modelo in resultados["modelos_fallidos"]:
                st.warning(f"**{modelo['nombre']}**: {modelo['error']}")


def _mejor_modelo(resultados: dict) -> None:
    st.subheader(":material/trophy: Mejor modelo")
    mejor = resultados["mejor_modelo"]
    col1, col2 = st.columns(2)
    with col1:
        st.write(f"**Modelo:** {mejor['nombre']}")
        st.write(f"**Elegido por:** {criterios.nombre_de_la_regla(resultados)}")
        st.write(f"**Tiempo de entrenamiento:** {mejor['tiempo_entrenamiento']:.4f} segundos")
    with col2:
        metrica = criterios.metrica_del_entrenamiento(resultados)
        for etiqueta, valor in tablas.resumen_de_modelo(mejor, metrica, resultados).items():
            st.metric(etiqueta, valor)
    if not criterios.es_anterior(resultados):
        st.caption(
            "Los datos de prueba no intervienen en la elección: muestran cómo le va con datos que no vio. "
            "Por eso otro modelo puede tener una métrica de prueba más alta."
        )


def _comparacion(resultados: dict) -> None:
    metrica_cv = criterios.etiqueta(criterios.metrica_del_entrenamiento(resultados))
    st.caption(
        f"Orden: {criterios.nombre_de_la_regla(resultados)}. «Validación cruzada» es {metrica_cv} con los datos "
        "de entrenamiento (media ± desviación); las demás métricas son de los datos de prueba."
    )
    st.dataframe(
        tablas.tabla_benchmarking(resultados), hide_index=True, alt="Métricas y tiempo de cada modelo entrenado"
    )

    st.subheader(":material/bar_chart: Visualización de resultados")
    opciones = {
        "cv_score_media": f"{metrica_cv} (validación cruzada)",
        **{clave: f"{etiqueta} (prueba)" for clave, etiqueta in tablas.metricas_de(resultados).items()},
    }
    col1, col2 = st.columns(2)
    with col1:
        metrica = st.selectbox(
            "Métrica a visualizar:",
            options=list(opciones),
            format_func=opciones.get,
            key=f"ranking_metrica_{resultados['tipo_problema']}",
            persist_state="session",
        )
    with col2:
        orden = st.segmented_control(
            "Orden:",
            options=["Descendente", "Ascendente"],
            default="Ascendente" if metrica in criterios.MENOR_ES_MEJOR else "Descendente",
            required=True,
            key=f"ranking_orden_{metrica}",  # cada métrica arranca con el orden que le corresponde
            persist_state="session",
        )
    mostrar_figura(
        graficos_comparacion.grafico_ranking(
            resultados["modelos_exitosos"], metrica, opciones[metrica], orden == "Descendente"
        ),
        alt=f"{opciones[metrica]} de cada modelo, para compararlos",
    )
