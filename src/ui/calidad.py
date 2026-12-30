"""Vistas de Analizar calidad: una función por pestaña, cada una con sus propias variables."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.state.estado import estado
from src.ui import etiquetas, pestanas

# Una columna como el lote tiene cientos: las barras no se leerían
CATEGORIAS_EN_EL_GRAFICO = 20


def mostrar(df: pd.DataFrame) -> None:
    pestanas.mostrar(
        {
            ":material/table_view: Vista general": lambda: _vista_general(df),
            ":material/functions: Estadísticas": lambda: _estadisticas(df),
            ":material/search: Nulos y Duplicados": lambda: _nulos_y_duplicados(df),
            ":material/bar_chart: Distribuciones": lambda: _distribuciones(df),
            ":material/target: vs Objetivo": lambda: _contra_objetivo(df),
        },
        clave="pestana_calidad",
    )


def _numericas(df: pd.DataFrame) -> list:
    return list(df.select_dtypes(include=np.number).columns)


def _categoricas(df: pd.DataFrame) -> list:
    return list(df.select_dtypes(include=["object", "category"]).columns)


def _vista_general(df: pd.DataFrame) -> None:
    st.header("Vista general")
    st.markdown("""
    **Objetivo:** Observar las primeras filas y los tipos de variables para familiarizarse con la estructura y el contenido del dataset.
    """)
    st.dataframe(df.head(), width="stretch", hide_index=True, alt="Primeras filas del dataset")
    st.write("**Tipos de variables:**")
    tipos = pd.DataFrame({"Columna": df.columns, "Tipo": [etiquetas.tipo_de_dato(t) for t in df.dtypes]})
    st.dataframe(tipos, width="stretch", height=300, hide_index=True, alt="Tipo de dato de cada columna")
    st.caption("Variables numéricas permiten análisis estadístico y visualizaciones como histogramas y boxplots. Las categóricas son útiles para análisis de frecuencia y segmentación.")


def _estadisticas(df: pd.DataFrame) -> None:
    st.header("Estadísticas descriptivas")
    st.markdown("""
    **Objetivo:** Resumir la tendencia central, dispersión y valores extremos de las variables. Permite detectar posibles errores, outliers y rangos inesperados.
    """)
    st.write("**Variables numéricas:**")
    st.dataframe(df.describe().T, width="stretch", height=300, alt="Resumen estadístico de las variables numéricas")
    st.caption("Valores atípicos en mínimo/máximo o una desviación estándar muy alta pueden indicar outliers o errores de carga.")
    st.write("**Variables categóricas:**")
    categoricas = _categoricas(df)
    if categoricas:
        st.dataframe(
            df[categoricas].describe().T, width="stretch", height=300,
            alt="Valores distintos y más frecuente de cada variable categórica",
        )
        st.caption("Categorías con muy baja frecuencia pueden ser errores, valores nulos o categorías poco informativas.")
    else:
        st.info("No hay variables categóricas.")


def _nulos_y_duplicados(df: pd.DataFrame) -> None:
    st.header("Valores nulos y duplicados")
    st.markdown("""
    **Objetivo:** Identificar la presencia y el patrón de valores faltantes y duplicados, que pueden afectar la calidad del análisis y los modelos.
    """)
    nulos = df.isnull().sum()
    tabla = pd.DataFrame({"Nulos": nulos, "%": (nulos / len(df) * 100).round(2)})
    con_nulos = tabla[tabla["Nulos"] > 0]
    if not con_nulos.empty:
        st.dataframe(con_nulos, width="stretch", alt="Columnas con valores faltantes y su porcentaje")
        st.caption("Columnas con alto porcentaje de nulos pueden requerir imputación, eliminación o revisión de la fuente de datos.")
    else:
        st.success("No se detectaron valores nulos en ninguna columna.")
    duplicadas = df.duplicated().sum()
    if duplicadas > 0:
        st.write(f"**Filas duplicadas:** {duplicadas}")
        st.caption("Duplicados pueden indicar errores de carga, registros repetidos o procesos de integración incompletos.")
    else:
        st.success("No se detectaron filas duplicadas en el dataset.")


def _distribuciones(df: pd.DataFrame) -> None:
    st.header("Distribución de variables")
    st.markdown("""
    **Objetivo:** Visualizar la forma y dispersión de las variables para detectar asimetrías, valores extremos y patrones inusuales.
    """)
    numericas, categoricas = _numericas(df), _categoricas(df)
    if numericas:
        columna = st.selectbox("Variable numérica", numericas, key="distribucion_num", persist_state="session")
        st.plotly_chart(
            _histograma(df, columna), width="stretch", alt=f"Cómo se distribuye {columna} y qué valores son extremos",
        )
        st.caption("Distribuciones sesgadas o multimodales pueden requerir transformaciones o segmentación adicional.")
    else:
        st.info("No hay variables numéricas.")
    if categoricas:
        columna = st.selectbox("Variable categórica", categoricas, key="distribucion_cat", persist_state="session")
        frecuencias = df[columna].value_counts()
        st.plotly_chart(
            _frecuencias(frecuencias.head(CATEGORIAS_EN_EL_GRAFICO), columna), width="stretch",
            alt=f"Frecuencia de cada categoría de {columna}",
        )
        if len(frecuencias) > CATEGORIAS_EN_EL_GRAFICO:
            st.caption(f"Se muestran las {CATEGORIAS_EN_EL_GRAFICO} categorías más frecuentes de {len(frecuencias)}.")
        st.caption("Categorías dominantes pueden indicar desbalance o necesidad de agrupar valores poco frecuentes.")


def _histograma(df: pd.DataFrame, columna: str):
    """El boxplot de arriba muestra la mediana, los cuartiles y los valores extremos."""
    figura = px.histogram(df, x=columna, nbins=30, marginal="box", title=f"Distribución de {columna}")
    figura.update_traces(notched=False, selector={"type": "box"})
    figura.update_yaxes(title_text="Frecuencia", row=1, col=1)
    figura.update_layout(height=480)
    return figura


def _frecuencias(frecuencias: pd.Series, columna: str):
    figura = px.bar(
        x=frecuencias.index.astype(str), y=frecuencias.to_numpy(), title=f"Frecuencia de {columna}",
        labels={"x": columna, "y": "Frecuencia"},
    )
    figura.update_xaxes(type="category")
    return figura


def _contra_objetivo(df: pd.DataFrame) -> None:
    st.header("Comparativa con la variable objetivo")
    st.markdown("""
    Visualiza cómo se relacionan las variables explicativas seleccionadas con la variable objetivo. Esta sección ayuda a identificar relaciones predictivas y patrones útiles para el modelado.
    """)
    objetivo = _elegir_objetivo(df)
    explicativas = _elegir_explicativas(df, objetivo)
    if not explicativas:
        st.warning("Seleccionar al menos una variable explicativa para ver los gráficos comparativos.")
    else:
        if len(explicativas) > 15:
            st.warning("Hay más de 15 variables explicativas seleccionadas: el procesamiento puede tardar. Conviene reducir la selección.")
        # Se recuerda qué se pidió: al volver de otra pestaña el botón ya no figura como pulsado
        if st.button("Mostrar análisis comparativo y avanzado", width="stretch"):
            estado.comparativo_pedido = (objetivo, explicativas)
        if estado.comparativo_pedido == (objetivo, explicativas):
            _comparativo(df, objetivo, explicativas)
    _recomendaciones(df)


def _elegir_objetivo(df: pd.DataFrame) -> str:
    columnas = list(df.columns)
    if estado.target_col not in columnas:
        configurada = estado.variable_objetivo
        estado.target_col = configurada if configurada in columnas else columnas[0]
    objetivo = st.selectbox(
        "Variable objetivo (target)", columnas, index=columnas.index(estado.target_col), key="target_selector"
    )
    estado.target_col = objetivo
    st.info(f"Variable objetivo seleccionada: **{objetivo}** (solo para estos gráficos; la del modelado se elige en «Configurar datos»)")
    return objetivo


def _elegir_explicativas(df: pd.DataFrame, objetivo: str) -> list:
    numericas = [c for c in _numericas(df) if c != objetivo]
    categoricas = [c for c in _categoricas(df) if c != objetivo]
    with st.container():
        st.markdown("**Variables explicativas para el análisis comparativo:**")
        izquierda, derecha = st.columns(2)
        with izquierda:
            st.caption(f"Variables numéricas disponibles: {len(numericas)}")
            elegidas_num = st.multiselect(
                "Variables numéricas", numericas, default=[], key="explicativas_num_selector", persist_state="session"
            )
        with derecha:
            st.caption(f"Variables categóricas disponibles: {len(categoricas)}")
            elegidas_cat = st.multiselect(
                "Variables categóricas", categoricas, default=[], key="explicativas_cat_selector", persist_state="session"
            )
    return list(elegidas_num) + list(elegidas_cat)


def _comparativo(df: pd.DataFrame, objetivo: str, explicativas: list) -> None:
    todas_las_numericas = _numericas(df)
    numericas = [c for c in explicativas if c in todas_las_numericas]
    categoricas = [c for c in explicativas if c not in numericas]
    tipo = df[objetivo].dtype
    if tipo == "object" or str(tipo).startswith("category") or df[objetivo].nunique() < 10:
        _comparar_con_clases(df, objetivo, numericas, categoricas)
    else:
        _comparar_con_valores(df, objetivo, numericas, categoricas)
    st.caption("Estos gráficos ayudan a identificar relaciones predictivas y patrones útiles para el modelado.")


def _comparar_con_clases(df: pd.DataFrame, objetivo: str, numericas: list, categoricas: list) -> None:
    st.markdown("### Boxplot de variables numéricas por clase de la variable objetivo")
    for columna in numericas:
        figura = px.box(df, x=objetivo, y=columna, points="outliers", title=f"Boxplot de {columna} según {objetivo}")
        st.plotly_chart(figura, width="stretch", alt=f"Cómo cambia {columna} según {objetivo}")
    st.markdown("### Distribución de variables categóricas vs objetivo")
    for columna in categoricas:
        cruce = pd.crosstab(df[columna], df[objetivo])
        st.plotly_chart(
            px.bar(cruce, barmode="group", title=f"{columna} vs {objetivo}", labels={"value": "Casos"}), width="stretch",
            alt=f"Casos de cada clase de {objetivo} en cada categoría de {columna}",
        )


def _comparar_con_valores(df: pd.DataFrame, objetivo: str, numericas: list, categoricas: list) -> None:
    st.markdown("### Variables numéricas frente a la variable objetivo")
    if numericas:
        columnas = st.columns(2)
        for i, columna in enumerate(numericas):
            figura = px.scatter(df, x=columna, y=objetivo, title=f"{columna} vs {objetivo}")
            columnas[i % 2].plotly_chart(figura, width="stretch", alt=f"Relación entre {columna} y {objetivo}")
    st.markdown("### Boxplot de la variable objetivo por categorías")
    if not categoricas:
        st.info("No hay variables categóricas seleccionadas para comparar con la variable objetivo.")
    for columna in categoricas:
        figura = px.box(df, x=columna, y=objetivo, points="outliers", title=f"Boxplot de {objetivo} según {columna}")
        st.plotly_chart(figura, width="stretch", alt=f"Cómo cambia {objetivo} según {columna}")


def _recomendaciones(df: pd.DataFrame) -> None:
    st.write("---")
    st.header("Recomendaciones y hallazgos clave")
    recomendaciones = []
    if df.isnull().sum().sum() > 0:
        recomendaciones.append("Hay columnas con valores nulos. Conviene imputar o eliminar filas o columnas según el caso.")
    if df.duplicated().sum() > 0:
        recomendaciones.append("Existen filas duplicadas. Se recomienda revisar y limpiar duplicados.")
    for columna in _numericas(df):
        asimetria = df[columna].skew()
        if abs(asimetria) > 1:
            recomendaciones.append(f"La variable '{columna}' presenta alta asimetría (skewness={asimetria:.2f}). Conviene considerar transformaciones.")
    if not recomendaciones:
        st.success("No se detectaron problemas importantes en el análisis exploratorio.")
    for recomendacion in recomendaciones:
        st.warning(recomendacion)
