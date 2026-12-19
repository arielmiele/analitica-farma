"""Vistas de la página de entrenamiento. Solo presentación: el cálculo está en servicios y dominio."""
import streamlit as st

from src.modelos import graficos_comparacion, preprocesamiento, tablas
from src.modelos.entrenador import METRICAS_CV_CLASIFICACION
from src.services import entrenamiento
from src.state.estado import estado
from src.ui.avisos_modelos import mostrar_modelos_con_error
from src.ui.graficos import mostrar_figura

_AYUDA = """
### Evaluación de Modelos

Esta página le permite ejecutar un benchmarking automático de múltiples algoritmos de Machine Learning
para encontrar el modelo que mejor se ajusta a sus datos.

**Beneficios:**
- Entrena y compara diversos modelos con un solo clic
- Muestra métricas de rendimiento comparativas
- Identifica el mejor modelo según el tipo de problema
- Continúa con el proceso incluso si algunos modelos fallan

**Requisitos previos:**
- Haber cargado un conjunto de datos
- Haber definido una variable objetivo
- Haber limpiado y preparado los datos adecuadamente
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
    with st.expander("📈 Estadísticas de entrenamiento", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"**Total de entrenamientos:** {estado.total_entrenamientos}")
            st.write(f"**Último entrenamiento:** {estado.ultimo_entrenamiento or 'No disponible'}")
        with col2:
            if "id" in estado.resultados_benchmarking:
                st.write(f"**ID del último benchmarking:** {estado.resultados_benchmarking['id']}")


def ayuda() -> None:
    with st.expander("ℹ️ Acerca de esta página", expanded=False):
        st.markdown(_AYUDA)


def configuracion(df):
    """
    Muestra el dataset y deja elegir objetivo y tipo de problema.

    Returns:
        tuple: (variable objetivo, tipo de problema)
    """
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📊 Información del dataset")
        st.write(f"**Filas:** {df.shape[0]}")
        st.write(f"**Columnas:** {df.shape[1]}")
        if st.checkbox("Ver primeras filas del dataset", value=False):
            st.dataframe(df.head())
    with col2:
        st.subheader("🎯 Configuración del modelo")
        return _elegir_objetivo(df)


def _elegir_objetivo(df):
    columnas = df.columns.tolist()
    configurada = estado.variable_objetivo
    objetivo = st.selectbox(
        "Seleccione la variable objetivo (target):",
        options=columnas,
        index=columnas.index(configurada) if configurada in columnas else None,
        placeholder="Seleccione una variable objetivo...",
    )
    if not objetivo:
        return objetivo, estado.tipo_problema or "clasificacion"
    estado.variable_objetivo = objetivo

    y = df[objetivo]
    opciones = ["clasificacion", "regresion"]
    # El tipo que eligió el usuario vale para su objetivo; para otra columna, se detecta
    if objetivo == configurada and estado.tipo_problema:
        sugerido = estado.tipo_problema
    else:
        sugerido = preprocesamiento.detectar_tipo_problema(y)
    tipo = st.radio("Tipo de problema:", options=opciones, index=opciones.index(sugerido))
    estado.tipo_problema = tipo
    _distribucion(y, objetivo, tipo)
    return objetivo, tipo


def _distribucion(y, objetivo: str, tipo: str) -> None:
    if tipo == "clasificacion":
        st.write(f"**Clases únicas:** {len(y.unique())}")
        if st.checkbox("Ver distribución de clases", value=False):
            mostrar_figura(graficos_comparacion.grafico_clases(y, objetivo))
    else:
        st.write(f"**Rango de valores:** {y.min()} a {y.max()}")
        if st.checkbox("Ver distribución de valores", value=False):
            mostrar_figura(graficos_comparacion.grafico_valores(y, objetivo))


def opciones_avanzadas():
    """
    Returns:
        tuple: (proporción de test, métrica de validación cruzada)
    """
    st.subheader("🚀 Ejecutar benchmarking de modelos")
    st.info("""
        📌 **Nota importante:** El entrenamiento de modelos solo se ejecutará cuando presione el botón "Iniciar evaluación".
        Si recarga la página, se mostrarán los resultados del último entrenamiento sin volver a ejecutar el proceso.
    """)
    with st.expander("Opciones avanzadas"):
        test_size = st.slider(
            "Porcentaje de datos para prueba (test):",
            min_value=0.1, max_value=0.5, value=0.2, step=0.05, format="%.2f",
            key="opcion_test_size", persist_state="session",
        )
        metrica_cv = st.selectbox(
            "Métrica de validación cruzada (clasificación):",
            options=list(METRICAS_CV_CLASIFICACION),
            format_func=METRICAS_CV_CLASIFICACION.get,
            key="opcion_metrica_cv",
            persist_state="session",
            help="F1 macro y balanced accuracy pesan igual todas las clases; "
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
            f"⚠️ **La selección de predictores cambió desde el último entrenamiento.** "
            f"El modelo entrenado usó {len(entrenadas)} variables; la configuración actual tiene {len(actuales)}. "
            "**Reentrená el modelo** para que sea consistente con la nueva selección antes de evaluar o explicar.",
            icon="🔄",
        )


def boton_iniciar(df, objetivo, tipo, test_size, metrica_cv) -> None:
    if not st.button("🔍 Iniciar evaluación de modelos", type="primary"):
        return
    if not objetivo:
        st.error("⚠️ Debe seleccionar una variable objetivo.")
        return
    if not estado.variables_predictoras:
        st.info("ℹ️ No se encontró una selección de predictores previa. Se usarán todas las columnas disponibles.")

    plan = entrenamiento.plan_de_entrenamiento(
        df, estado.variables_predictoras, objetivo, tipo, test_size, metrica_cv
    )
    estado.variables_predictoras = plan["config"]["variables_predictoras"]
    estado.datos_pre_entrenamiento = plan
    estado.paso_entrenamiento = "configurar_fechas" if plan["columnas_fecha"] else "ejecutar_entrenamiento"
    st.rerun()


# ── Pasos del entrenamiento ──────────────────────────────────────────────────

def configurar_fechas(df, plan: dict) -> None:
    st.subheader("🗓️ Configuración de columnas de fecha")
    st.write("Seleccione cómo desea manejar las columnas de fecha detectadas antes de continuar con el entrenamiento.")
    st.caption(f"Columnas detectadas: {', '.join(plan['columnas_fecha'])}")
    opcion = st.radio("¿Cómo desea manejar las columnas de fecha?", _OPCIONES_FECHA, index=0)

    X = df[plan["config"]["variables_predictoras"]]
    vista, hecho = preprocesamiento.tratar_fechas(X, plan["columnas_fecha"], opcion)
    for columna, motivo in hecho["errores"].items():
        st.warning(f"No se pudo previsualizar la conversión de '{columna}': {motivo}")
    with st.expander("👁️ Vista previa de datos procesados", expanded=False):
        st.dataframe(vista.head())
        st.write(f"Columnas originales: {X.shape[1]}")
        st.write(f"Columnas después del procesamiento: {vista.shape[1]}")

    if st.button("✅ Confirmar y continuar con el entrenamiento", type="primary"):
        estado.datos_pre_entrenamiento = {**plan, "opcion_fecha": opcion}
        estado.paso_entrenamiento = "ejecutar_entrenamiento"
        st.rerun()


def ejecutar(df, plan: dict) -> None:
    try:
        with st.spinner("Entrenando y evaluando múltiples modelos..."):
            resultados, fechas = entrenamiento.entrenar(
                df, plan,
                id_usuario=estado.usuario_id or 1,
                usuario=estado.usuario,
                id_sesion=estado.sesion,
            )
    except Exception as e:  # el servicio ya lo auditó
        estado.paso_entrenamiento = None  # si no, cada recarga reintentaría
        st.error(f"❌ Error al ejecutar el benchmarking: {e}")
        return
    estado.registrar_resultados(resultados, plan["config"])
    _avisar_fechas(fechas)
    st.success("✅ Evaluación de modelos completada con éxito. Vea los resultados a continuación.")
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
        st.success("🔍 Mostrando resultados del último benchmarking ejecutado.")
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
    if ultimo:
        st.info("🔍 Mostrando resultados del último benchmarking guardado en la base de datos.")
        estado.resultados_benchmarking = ultimo
        resumen(ultimo)


# ── Resultados ───────────────────────────────────────────────────────────────

def resumen(resultados: dict) -> None:
    if not resultados:
        st.warning("No hay resultados disponibles.")
        return
    st.subheader("📊 Resumen de resultados")
    mostrar_modelos_con_error(resultados)
    for aviso in resultados.get("avisos", []):
        st.warning(f"⚠️ {aviso}")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total de modelos evaluados", f"{resultados['total_modelos']}")
    col2.metric("Modelos exitosos", f"{len(resultados['modelos_exitosos'])}")
    col3.metric("Modelos fallidos", f"{len(resultados['modelos_fallidos'])}")

    if resultados["mejor_modelo"]:
        _mejor_modelo(resultados)

    st.subheader("📋 Comparación de modelos")
    if resultados["modelos_exitosos"]:
        _comparacion(resultados)

    if resultados["modelos_fallidos"]:
        with st.expander("⚠️ Modelos con errores"):
            for modelo in resultados["modelos_fallidos"]:
                st.warning(f"**{modelo['nombre']}**: {modelo['error']}")
    _proximos_pasos()


def _mejor_modelo(resultados: dict) -> None:
    st.subheader("🏆 Mejor modelo")
    mejor = resultados["mejor_modelo"]
    col1, col2 = st.columns(2)
    with col1:
        st.write(f"**Modelo:** {mejor['nombre']}")
        st.write(f"**Tiempo de entrenamiento:** {mejor['tiempo_entrenamiento']:.4f} segundos")
    with col2:
        if resultados["tipo_problema"] == "clasificacion":
            st.metric("Accuracy", f"{mejor['metricas']['accuracy']:.4f}")
            st.metric("F1-Score", f"{mejor['metricas']['f1']:.4f}")
        else:
            st.metric("R²", f"{mejor['metricas']['r2']:.4f}")
            st.metric("RMSE", f"{mejor['metricas']['rmse']:.4f}")


def _comparacion(resultados: dict) -> None:
    # Los resultados anteriores no guardaban la métrica de validación cruzada
    metrica_cv = resultados.get("metrica_cv")
    if metrica_cv:
        st.caption(f"CV Score: {METRICAS_CV_CLASIFICACION.get(metrica_cv, 'R²')}")
    st.dataframe(tablas.tabla_benchmarking(resultados))

    st.subheader("📈 Visualización de resultados")
    etiquetas = tablas.metricas_de(resultados["tipo_problema"])
    col1, col2 = st.columns(2)
    with col1:
        metrica = st.selectbox(
            "Seleccione métrica para visualizar:",
            options=list(etiquetas),
            format_func=etiquetas.get,
            key=f"ranking_metrica_{resultados['tipo_problema']}",
            persist_state="session",
        )
    with col2:
        orden = st.radio(
            "Orden:",
            options=["Descendente", "Ascendente"],
            index=0 if metrica in ["accuracy", "f1", "r2"] else 1,
        )
    mostrar_figura(graficos_comparacion.grafico_ranking(
        resultados["modelos_exitosos"], metrica, etiquetas[metrica], orden == "Descendente"
    ))


def _proximos_pasos() -> None:
    st.subheader("⏩ Próximos pasos")
    st.write("""
    Ahora que ha completado el benchmarking de modelos, puede:
    1. **Evaluar detalladamente** los modelos para analizar su rendimiento a fondo
    2. **Consultar la recomendación** de modelo para obtener sugerencias basadas en sus datos
    """)
    col1, col2 = st.columns(2)
    with col1:
        if st.button("📊 Ir a Evaluación detallada", width="stretch"):
            st.switch_page("pages/Machine Learning/06_Evaluar_Modelos.py")
    with col2:
        if st.button("👑 Ir a Recomendación de modelo", width="stretch"):
            st.switch_page("pages/Machine Learning/08_Recomendar_Modelo.py")
