import streamlit as st
from src.datos.cargador import cargar_datos_entrada
from src.audit.logger import log_audit
from src.state.estado import estado
from src.ui import etiquetas, explicar_modelo
from src.ui.flujo import abrir_paso, cerrar_paso

abrir_paso("explicar")

st.markdown("""
Cuánto influye cada variable predictora en el modelo elegido, calculado con SHAP.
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

entrenados = (estado.resultados_benchmarking or {}).get('modelos_exitosos', [])
if modelo_id not in [m['nombre'] for m in entrenados]:
    st.warning("El modelo elegido no está disponible entre los modelos entrenados. Hay que volver a entrenar o a recomendar un modelo.")
    st.stop()

st.info(f"Modelo a explicar: **{modelo_id}**", icon=":material/smart_toy:")

# Obtener la columna objetivo persistida desde la configuración de datos
columna_objetivo = estado.variable_objetivo

# Cargar datos de entrada y mostrar información previa
X, y = None, None
try:
    if columna_objetivo:
        X, y = cargar_datos_entrada(
            estado.df, columna_objetivo=columna_objetivo, id_sesion=estado.sesion, usuario=estado.usuario
        )
    else:
        X, y = cargar_datos_entrada(estado.df, id_sesion=estado.sesion, usuario=estado.usuario)
except Exception as e:
    st.warning(f"No se pudo cargar el dataset: {e}")

if X is not None and not X.empty:
    with st.expander("Información del dataset de entrada", icon=":material/table_view:"):
        st.write(f"**Filas:** {X.shape[0]}  |  **Columnas:** {X.shape[1]}")
        st.dataframe(
            {"Columna": list(X.columns), "Tipo": [etiquetas.tipo_de_dato(t) for t in X.dtypes]},
            hide_index=True, alt="Tipo de dato de cada columna",
        )
        st.dataframe(X.head(10), hide_index=True, alt="Primeras filas de las variables predictoras")
    if y is None:
        st.warning("No se detectó columna objetivo. Verificar la configuración de datos.")
else:
    st.warning("No se pudo mostrar información del dataset. Verifique la carga de datos.")

if st.button("Explicar modelo"):
    explicar_modelo.calcular(modelo_id, X, y)

# Se dibuja desde el estado: volver a esta página no recalcula
explicar_modelo.mostrar(modelo_id)

cerrar_paso("explicar")

# Si ocurre un error crítico en la carga, mostrar depuración y detener ejecución
if X is None or (hasattr(X, 'empty') and X.empty):
    st.warning("No se pudo cargar el dataset o está vacío. Ver la información de depuración abajo.")
    with st.expander("Depuración (siempre visible si hay error de carga)", icon=":material/build:", expanded=True):
        st.markdown("**Depuración de estado de sesión y dataset**")
        debug_data = [
            ("variable_objetivo en sesión", estado.variable_objetivo),
            ("Columnas en X", list(X.columns) if X is not None else None),
            ("y (nombre y tipo)", f"{getattr(y, 'name', None)} | {type(y)}" if y is not None else None),
            ("X shape", X.shape if X is not None else None),
            ("y shape", y.shape if y is not None else None),
            ("Modelo recomendado", modelo_id),
        ]
        st.table([[k, v if v not in [None, [], ''] else ':red[None o vacío]'] for k, v in debug_data], alt="Datos de la sesión para depurar la carga")
        st.markdown("**Estado de sesión relevante:**")
        st.json({k: getattr(estado, k) for k in ['df', 'filename', 'variable_objetivo', 'metodo_carga', 'upload_timestamp']})
        st.info("Si 'variable_objetivo' es None o las columnas están vacías, revisa la configuración de datos y asegúrate de completar el paso de configuración antes de explicar el modelo.")
    st.stop()