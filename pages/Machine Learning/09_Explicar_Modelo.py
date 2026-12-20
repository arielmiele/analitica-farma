import streamlit as st
from src.modelos.entrenador import cargar_modelo_entrenado
from src.datos.cargador import cargar_datos_entrada
from src.audit.logger import log_audit
from src.errores import ErrorDeOperacion
from src.state.estado import estado
from src.ui import explicar_modelo

st.title("🧠 Explicar modelo")

st.markdown("""
Interpretación del modelo elegido: importancia de cada variable predictora, calculada con SHAP.
El modelo a explicar es el recomendado o el que se eligió en el paso anterior.
""")

# Obtener modelo recomendado de la sesión
# Log de acceso a la página
if estado.primera_vez("ACCESO_PAGINA:explicar_modelo"):
    log_audit(
        usuario=estado.usuario,
        accion="ACCESO_PAGINA",
        entidad="explicar_modelo",
        id_entidad="",
        detalles="Acceso a la página de explicación de modelo",
        id_sesion=estado.sesion
    )

modelo_recomendado = estado.modelo_final

if not modelo_recomendado or not isinstance(modelo_recomendado, dict) or not modelo_recomendado.get('modelo_recomendado'):
    st.warning("Primero hay que recomendar o elegir un modelo (paso «Recomendar modelo»).")
    st.stop()

modelo_id = modelo_recomendado['modelo_recomendado'].get('nombre')

# Cargar modelos disponibles y buscar el modelo recomendado
try:
    modelos_disponibles = cargar_modelo_entrenado(
        listar=True, id_usuario=estado.usuario_id, usuario=estado.usuario, id_sesion=estado.sesion
    )
except ErrorDeOperacion as e:
    st.error(f"❌ {e}")
    st.stop()
if not modelos_disponibles or modelo_id not in modelos_disponibles:
    st.warning("El modelo elegido no está disponible entre los modelos entrenados. Hay que volver a entrenar o a recomendar un modelo.")
    st.stop()

st.info(f"Modelo a explicar: **{modelo_id}**", icon="🤖")

# Obtener la columna objetivo persistida desde la configuración de datos
columna_objetivo = estado.variable_objetivo

# Cargar datos de entrada y mostrar información previa
X, y, info = None, None, None
try:
    if columna_objetivo:
        X, y = cargar_datos_entrada(estado.df, columna_objetivo=columna_objetivo)
    else:
        X, y = cargar_datos_entrada(estado.df)
    if X is not None and not X.empty:
        info = {
            'Filas': X.shape[0],
            'Columnas': X.shape[1],
            'Columnas disponibles': list(X.columns),
            'Tipos de datos': X.dtypes.astype(str).to_dict(),
        }
except Exception as e:
    st.warning(f"No se pudo cargar el dataset: {e}")

if info:
    st.markdown("### Información del dataset de entrada")
    st.write("**Filas:** {}  |  **Columnas:** {}".format(info['Filas'], info['Columnas']))
    with st.expander("Ver columnas disponibles", expanded=False):
        st.write(", ".join(info['Columnas disponibles']))
    with st.expander("Ver tipos de datos", expanded=False):
        st.json(info['Tipos de datos'])
    if X is not None:
        with st.expander("Primeras 10 filas del dataset de entrada", expanded=False):
            st.dataframe(X.head(10))
    if y is not None:
        st.success(f"Columna objetivo detectada: **{columna_objetivo if columna_objetivo else (y.name if hasattr(y, 'name') else str(y))}**")
    else:
        st.warning("No se detectó columna objetivo. Verificar la configuración de datos.")
else:
    st.warning("No se pudo mostrar información del dataset. Verifique la carga de datos.")

# Mensaje de importancia del análisis en un expander
with st.expander("ℹ️ ¿Por qué es importante este análisis?", expanded=False):
    st.markdown("""
    La explicación de modelos mediante SHAP permite identificar qué variables tienen mayor influencia en las predicciones del modelo. Esto ayuda a:
    - Validar que el modelo utiliza información relevante y no sesgada.
    - Comunicar resultados de manera transparente a equipos técnicos y no técnicos.
    - Detectar posibles riesgos regulatorios o de negocio asociados a variables sensibles.
    - Mejorar la confianza y la interpretabilidad de los modelos en entornos industriales y farmacéuticos.
    
    **¿Cómo interpretar los resultados?**
    - El gráfico de barras muestra la importancia media de cada variable: cuanto mayor, más impacto tiene en las predicciones.
    - El summary plot de SHAP permite ver cómo los valores altos o bajos de cada variable afectan la salida del modelo.
    - Estos resultados sirven para discutir con el equipo y tomar decisiones informadas sobre el uso del modelo.
    """)

if st.button("Explicar modelo"):
    with st.spinner("Calculando importancias SHAP..."):
        explicar_modelo.calcular(modelo_id, X, y)

# Se dibuja desde el estado: volver a esta página no recalcula
explicar_modelo.mostrar(modelo_id)

# Botones de navegación
st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    if st.button("🔙 Volver a Recomendación de Modelo", width="stretch"):
        st.switch_page("pages/Machine Learning/08_Recomendar_Modelo.py")
with col2:
    if st.button("📊 Ir a la Generación de Reporte", width="stretch"):
        st.switch_page("pages/Reportes/10_Reporte.py")

# Si ocurre un error crítico en la carga, mostrar depuración y detener ejecución
if X is None or (hasattr(X, 'empty') and X.empty):
    st.warning("No se pudo cargar el dataset o está vacío. Ver la información de depuración abajo.")
    with st.expander("🔧 Depuración (siempre visible si hay error de carga)", expanded=True):
        st.markdown("**Depuración de estado de sesión y dataset**")
        debug_data = [
            ("variable_objetivo en sesión", estado.variable_objetivo),
            ("Columnas en X", list(X.columns) if X is not None else None),
            ("y (nombre y tipo)", f"{getattr(y, 'name', None)} | {type(y)}" if y is not None else None),
            ("info", info),
            ("X shape", X.shape if X is not None else None),
            ("y shape", y.shape if y is not None else None),
            ("Modelo recomendado", modelo_id),
        ]
        st.table([[k, v if v not in [None, [], ''] else ':red[None o vacío]'] for k, v in debug_data])
        st.markdown("**Estado de sesión relevante:**")
        st.json({k: getattr(estado, k) for k in ['df', 'filename', 'variable_objetivo', 'metodo_carga', 'upload_timestamp']})
        st.info("Si 'variable_objetivo' es None o las columnas están vacías, revisa la configuración de datos y asegúrate de completar el paso de configuración antes de explicar el modelo.")
    st.stop()