import streamlit as st

# Importar módulos del proyecto reorganizado
from src.database.init_db import init_db
from src.services.usuarios import ADMIN
from src.state.secretos import SecretoFaltante, cargar_configuracion, leer_secreto
from src.state.session_manager import SessionManager
from src.state import flujo
from src.state.estado import estado
from src.ui import bienvenida, menu

# Configuración global de la app. Sin page_title: cada pestaña del navegador toma el título de su página
# 320 px de barra: con los 300 de fábrica se corta «11. Predecir con datos nuevos (opcional)»
st.set_page_config(page_icon=":pill:", layout="wide", initial_sidebar_state=320)

# En px. En un monitor grande, sin tope, los campos y gráficos se estiran a todo el ancho
ANCHO_DEL_CONTENIDO = 1280

# Antes de tocar la base: define qué backend se usa
cargar_configuracion()

@st.cache_resource(show_spinner=False)
def _preparar_base():
    """Crea lo que falte, una vez por proceso: con Supabase cada llamada es una consulta."""
    init_db(lambda: leer_secreto("auth", "admin_password", "AUTH_ADMIN_PASSWORD"))


try:
    # Sin ella no se puede firmar ni verificar ningún modelo: mejor saberlo antes de entrenar
    leer_secreto("auth", "model_key", "AUTH_MODEL_KEY")
    _preparar_base()
except SecretoFaltante as e:
    st.error(str(e))
    st.stop()

# Inicializar el estado de sesión
SessionManager.init_session_state()

# Las páginas se registran siempre (con el menú propio, ver src/ui/menu.py), así una dirección
# interna también funciona sin sesión: lleva al login en lugar de mostrar «Page not found».
_ICONOS = {
    "cargar": "database_upload", "validar": "wand_stars", "analizar": "analytics",
    "configurar": "check_circle", "entrenar": "model_training", "evaluar": "network_intel_node",
    "validacion_cruzada": "science", "recomendar": "network_intelligence", "explicar": "psychology",
    "reporte": "report", "predecir": "online_prediction",
}


def _paginas_del_flujo():
    return {
        datos.id: st.Page(
            datos.pagina, title=datos.titulo, icon=f":material/{_ICONOS[datos.id]}:", url_path=datos.id
        )
        for datos in flujo.PASOS
    }


def _pagina_de_cuenta(**opciones):
    return st.Page("pages/Cuenta/Mi_Cuenta.py", title="Mi cuenta", icon=":material/account_circle:",
                   url_path="mi_cuenta", **opciones)


def _navegar_a_una_sola(pagina, direccion=None):
    """
    Las demás direcciones de la app llevan a la única página disponible; ocultas, sin menú.

    Args:
        direccion (str): la de `pagina` si es una de las de la app; Streamlit no admite repetirla
    """
    def volver():
        st.switch_page(pagina)

    direcciones = {**{datos.id: datos.titulo for datos in flujo.PASOS}, "mi_cuenta": "Mi cuenta", "usuarios": "Usuarios"}
    direcciones.pop(direccion, None)
    ocultas = [st.Page(volver, title=titulo, url_path=ruta, visibility="hidden") for ruta, titulo in direcciones.items()]
    actual = st.navigation([pagina, *ocultas], position="hidden")
    with st.container(horizontal_alignment="center"), st.container(width=ANCHO_DEL_CONTENIDO):
        actual.run()


if SessionManager.is_logged_in() and estado.debe_cambiar_password:
    menu.mostrar_solo_salida()
    _navegar_a_una_sola(_pagina_de_cuenta(default=True), "mi_cuenta")
elif SessionManager.is_logged_in():
    paginas = _paginas_del_flujo()
    paginas["mi_cuenta"] = _pagina_de_cuenta()
    if estado.usuario_rol == ADMIN:  # solo ordena el menú: el permiso lo comprueba el servicio
        paginas["usuarios"] = st.Page("pages/Cuenta/Usuarios.py", title="Usuarios", icon=":material/group:",
                                      url_path="usuarios")

    def inicio():
        bienvenida.mostrar(paginas)

    paginas["inicio"] = st.Page(inicio, title="Bienvenida", icon=":material/home:", url_path="inicio", default=True)
    otras = [paginas[clave] for clave in ("inicio", "mi_cuenta", "usuarios") if clave in paginas]
    pg = st.navigation([*otras, *[paginas[datos.id] for datos in flujo.PASOS]], position="hidden")
    # El menú va antes de la página: después de un st.stop() ya no se puede dibujar. Si la página
    # cambió algo de lo que muestra (hizo un paso, cargó un dataset), se redibuja con el estado nuevo.
    # Ese redibujo borraría los avisos que la página acaba de mostrar, así que se reponen.
    estado.olvidar_avisos_mostrados()
    antes = menu.lo_que_muestra()
    menu.mostrar(paginas)
    with st.container(horizontal_alignment="center"), st.container(width=ANCHO_DEL_CONTENIDO):
        pg.run()
    if menu.lo_que_muestra() != antes:
        estado.reponer_avisos()
        st.rerun()
else:
    _navegar_a_una_sola(
        st.Page("pages/00_Logueo.py", title="Iniciar sesión", icon=":material/login:", default=True)
    )
