import streamlit as st

# Importar módulos del proyecto reorganizado
from src.database.init_db import init_db
from src.state.secretos import SecretoFaltante, cargar_configuracion, leer_secreto
from src.state.session_manager import SessionManager
from src.ui.sidebar import SidebarComponents
from src.state.estado import estado

# Configuración global de la app (título e ícono en la pestaña)
st.set_page_config(page_title="Analitica Farma", page_icon=":pill:", layout="wide")

# Antes de tocar la base: define qué backend se usa
cargar_configuracion()

# Inicializar la base de datos (idempotente: solo crea si no existe)
try:
    # Sin ella no se puede firmar ni verificar ningún modelo: mejor saberlo antes de entrenar
    leer_secreto("auth", "model_key", "AUTH_MODEL_KEY")
    init_db(lambda: leer_secreto("auth", "admin_password", "AUTH_ADMIN_PASSWORD"))
except SecretoFaltante as e:
    st.error(str(e))
    st.stop()

# Inicializar el estado de sesión
SessionManager.init_session_state()

# Página de inicio: solo existe con la sesión iniciada
def bienvenida():
    st.title(f"🧪 ¡Bienvenido a Analítica Farma, {estado.usuario_nombre}!")
    st.write("Análisis de datos de procesos farmacéuticos, entrenamiento de modelos de machine learning y reporte en PDF.")
    st.subheader("Flujo de trabajo")
    st.markdown("""
    1. **Cargar datos**: importar un CSV o abrir un dataset guardado.
    2. **Validar datos y analizar su calidad**: revisar tipos, fechas, duplicados, nulos y estadísticas.
    3. **Configurar datos**: definir la variable objetivo, las predictoras y el tipo de problema.
    4. **Entrenar modelos**: comparar automáticamente varios algoritmos de machine learning.
    5. **Evaluar modelos**: ver las métricas y los gráficos de cada uno.
    6. **Recomendar modelo**: elegir el mejor según un criterio.
    7. **Explicar modelo**: ver qué variables influyen más (SHAP).
    8. **Generar reporte**: exportar el informe completo en PDF.

    > Opcional: **Validación cruzada**, para detectar overfitting y underfitting con curvas de aprendizaje.
    """)
    if st.button("📊 Cargar datos", type="primary"):
        st.switch_page("pages/Datos/01_Cargar_Datos.py")

# Crear el layout con sidebar permanente
if SessionManager.is_logged_in():    
    # Definición de páginas usando st.Page (cada una puede ser un script o función)
    pagina_inicio = st.Page(bienvenida, title="Bienvenida", icon=":material/home:", default=True)
    cargar_datos = st.Page("pages/Datos/01_Cargar_Datos.py", title="Cargar datos", icon=":material/database_upload:")
    validar_datos = st.Page("pages/Datos/02_Validar_Datos.py", title="Validar datos", icon=":material/wand_stars:")
    analizar_calidad = st.Page("pages/Datos/03_Analizar_Calidad.py", title="Analizar calidad", icon=":material/analytics:")
    configurar_datos = st.Page("pages/Datos/04_Configurar_Datos.py", title="Configurar datos", icon=":material/check_circle:")
    entrenar_modelos = st.Page("pages/Machine Learning/05_Entrenar_Modelos.py", title="Entrenar modelos", icon=":material/model_training:")
    evaluar_modelos = st.Page("pages/Machine Learning/06_Evaluar_Modelos.py", title="Evaluar modelos", icon=":material/network_intel_node:")
    validacion_cruzada = st.Page("pages/Machine Learning/07_Validacion_Cruzada.py", title="Validación cruzada", icon=":material/science:")
    recomendar_modelo = st.Page("pages/Machine Learning/08_Recomendar_Modelo.py", title="Recomendar modelo", icon=":material/network_intelligence:")
    explicar_modelo = st.Page("pages/Machine Learning/09_Explicar_Modelo.py", title="Explicar modelo", icon=":material/psychology:")
    reporte = st.Page("pages/Reportes/10_Reporte.py", title="Generar reporte", icon=":material/report:")
    
    # Mostrar información del sidebar usando el componente dedicado
    SidebarComponents.render_sidebar()
    
    # Navegación multipágina agrupada por secciones
    pg = st.navigation(
        {
            "Inicio": [pagina_inicio],
            "Datos": [cargar_datos, validar_datos, analizar_calidad, configurar_datos],
            "Machine Learning": [entrenar_modelos, evaluar_modelos, validacion_cruzada, recomendar_modelo, explicar_modelo],
            "Reporte": [reporte]
        }
    )
    
    # Ejecuta la navegación seleccionada
    pg.run()

else:
    # Página de login
    pagina_logueo = st.Page("pages/00_Logueo.py", title="Iniciar sesión", icon=":material/login:", default=True)
    pg = st.navigation([pagina_logueo])
    pg.run()