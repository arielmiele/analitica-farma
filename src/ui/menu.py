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

_SECCIONES = ("Datos", "Modelos", "Reporte")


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
    if siguiente.id == flujo.PASOS[-1].id and flujo.hecho(siguiente.id):
        return  # ya está todo hecho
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
    with st.sidebar:
        st.page_link(paginas["inicio"], label="Analítica Farma", icon=":material/home:")
        _dataset()
        _continuar(paginas, siguiente)
        for seccion in _SECCIONES:
            st.markdown(f"**{seccion.upper()}**")
            for datos in flujo.PASOS:
                if datos.seccion == seccion:
                    _paso(datos.id, paginas, siguiente)
        st.divider()
        st.page_link(paginas["mi_cuenta"], label="Mi cuenta", icon=":material/account_circle:")
        if "usuarios" in paginas:
            st.page_link(paginas["usuarios"], label="Usuarios", icon=":material/group:")
        _salida()


def _salida():
    usuario = SessionManager.get_user_info()
    st.caption(f"{usuario['usuario_nombre']} · {usuario['usuario_rol']}")
    if st.button("Cerrar sesión", key="cerrar_sesion", icon=":material/logout:"):
        SessionManager.logout()
        st.rerun()


def mostrar_solo_salida():
    """Con una contraseña temporal no hay a dónde ir: solo cambiarla o salir."""
    with st.sidebar:
        _salida()
