"""
Menú lateral: es la navegación y el progreso a la vez.

Cada paso muestra si está hecho, si es el que sigue o si está bloqueado hasta hacer el previo.
Se dibuja antes de la página, porque después de un st.stop() ya no se puede dibujar nada;
app.py lo redibuja si la página cambió algo de lo que muestra (ver `lo_que_muestra`).
"""
import streamlit as st

from src.state import flujo
from src.state.estado import estado
from src.state.session_manager import SessionManager

_SECCIONES = ("Datos", "Modelos", "Reporte", "Predicción")

_SALIR = "salir"
_OPCIONES_DE_CUENTA = {  # las demás claves son las de `paginas`
    "mi_cuenta": ":material/manage_accounts: Mi cuenta",
    "usuarios": ":material/group: Usuarios",
    _SALIR: ":material/logout: Cerrar sesión",
}

# El menú va compacto para entrar sin scroll en una notebook; si sobra alto, se separa.
# El selector se repite para ganarle a la clase con la que Streamlit fija el `gap`.
_AIRE_EN_VENTANAS_ALTAS = """
<style>
@media (min-height: 860px) {
    .st-key-menu.st-key-menu { gap: 0.75rem; }
}
</style>
"""


def _icono(id_paso, siguiente):
    if flujo.faltante(id_paso):
        return ":material/lock:"
    if flujo.hecho(id_paso):
        return ":material/check_circle:"
    return ":material/play_circle:" if id_paso == siguiente.id else ":material/radio_button_unchecked:"


def _dataset():
    if estado.df is None:
        st.caption("Sin dataset cargado")
        return
    filas, columnas = estado.df.shape
    st.caption(f"**{estado.filename or 'Sin nombre'}** · {filas:,} × {columnas}")
    modelo = (estado.modelo_final or {}).get("modelo_recomendado", {}).get("nombre")
    if modelo:
        st.caption(f"Modelo elegido: **{modelo}**")


def _paso(id_paso, paginas, siguiente):
    datos = flujo.paso(id_paso)
    etiqueta = f"{flujo.numero(id_paso)}. {datos.titulo}" + (" (opcional)" if datos.opcional else "")
    falta = flujo.faltante(id_paso)
    st.page_link(
        paginas[id_paso],
        label=etiqueta,
        icon=_icono(id_paso, siguiente),
        disabled=falta is not None,
        help=f"Primero: {falta.titulo.lower()}" if falta else None,
    )


def lo_que_muestra():
    """Lo que el menú refleja del estado; si cambia mientras corre una página, hay que redibujarlo."""
    df = estado.df
    modelo = (estado.modelo_final or {}).get("modelo_recomendado", {}).get("nombre")
    return (
        tuple(flujo.hecho(datos.id) for datos in flujo.PASOS),
        estado.filename, None if df is None else df.shape, modelo,
    )


def _continuar(paginas, siguiente):
    """El mismo botón en todas las páginas, siempre a la vista: seguir por donde corresponde."""
    if flujo.hecho(siguiente.id):
        return  # ya está todo lo obligatorio
    if estado.df is None and siguiente.id == flujo.PASOS[0].id:
        etiqueta = f"Empezar: {siguiente.titulo.lower()}"
    else:
        etiqueta = f"Continuar: {flujo.numero(siguiente.id)}. {siguiente.titulo.lower()}"
    if st.button(etiqueta, key="continuar", type="primary", icon=":material/arrow_forward:", width="stretch"):
        st.switch_page(paginas[siguiente.id])


def mostrar(paginas):
    """
    Args:
        paginas (dict): st.Page de cada paso (por id), 'inicio', 'mi_cuenta' y, si es administrador, 'usuarios'
    """
    siguiente = flujo.primero_pendiente()
    st.html(_AIRE_EN_VENTANAS_ALTAS)
    with st.sidebar, st.container(key="menu", gap="xxsmall"):
        st.page_link(paginas["inicio"], label="Analítica Farma", icon=":material/home:")
        _dataset()
        _continuar(paginas, siguiente)
        for seccion in _SECCIONES:
            st.caption(f"**{seccion.upper()}**")
            for datos in flujo.PASOS:
                if datos.seccion == seccion:
                    _paso(datos.id, paginas, siguiente)
        _cuenta(paginas)


def _usuario():
    usuario = SessionManager.get_user_info()
    return f"{usuario['usuario_nombre']} · {usuario['usuario_rol']}"


def _cuenta(paginas):
    """Lo que no es parte del flujo, plegado bajo el nombre de quien está conectado."""
    opciones = [clave for clave in _OPCIONES_DE_CUENTA if clave == _SALIR or clave in paginas]
    # Un menú y no un st.popover: se cierra solo al elegir, sin tapar el flujo en la página siguiente
    elegida = st.menu_button(
        _usuario(), opciones, format_func=_OPCIONES_DE_CUENTA.get, key="cuenta",
        icon=":material/account_circle:", width="stretch",
    )
    if elegida == _SALIR:
        _salir()
    elif elegida:
        st.switch_page(paginas[elegida])


def _salir():
    SessionManager.logout()
    st.rerun()


def mostrar_solo_salida():
    """Con una contraseña temporal no hay a dónde ir: solo cambiarla o salir."""
    with st.sidebar:
        st.caption(_usuario())
        if st.button("Cerrar sesión", key="cerrar_sesion", icon=":material/logout:"):
            _salir()
