"""
Presentación de la página «Usuarios»: el listado, el alta y las acciones sobre cada cuenta.

Las acciones corren antes de volver a leer las cuentas (callback o redibujo), así que lo que
tienen para decir queda en un aviso y la contraseña temporal, en `estado.password_temporal`.
"""
import pandas as pd
import streamlit as st

from src.errores import ErrorDeOperacion
from src.services import usuarios
from src.state.estado import estado
from src.ui.confirmacion import boton_con_confirmacion

SECCION = "usuarios"  # de los avisos


def _correo(email):
    """Como código: si no, Streamlit lo convierte en un enlace para escribirle."""
    return f"`{email}`"


def mostrar_password_temporal():
    """La dibuja una sola vez: después no queda ni en la sesión."""
    if estado.password_temporal is None:
        return
    email, temporal = estado.password_temporal
    estado.password_temporal = None
    with st.container(border=True):
        st.markdown(f"**Contraseña temporal de** {_correo(email)}")
        st.code(temporal, language=None)
        st.caption("Hay que copiarla ahora: no se vuelve a mostrar. Al entrar, la app pide cambiarla.")


def _estado_de(cuenta):
    if not cuenta["activo"]:
        return "Desactivada"
    return "Activa, con contraseña temporal" if cuenta["debe_cambiar_password"] else "Activa"


def tabla(cuentas):
    st.dataframe(
        pd.DataFrame([{
            "Nombre": c["nombre"],
            "Correo": c["email"],
            "Rol": c["rol"],
            "Estado": _estado_de(c),
            "Alta": str(c["fecha_creacion"])[:10],
        } for c in cuentas]),
        hide_index=True,
        alt="Cuentas de la aplicación, con su rol y su estado",
    )


def _hacer(accion, mensaje):
    """Ejecuta una acción del servicio y deja el resultado para mostrar. Devuelve si salió bien."""
    try:
        accion()
    except ErrorDeOperacion as e:
        estado.guardar_aviso(SECCION, "error", str(e))
        return False
    estado.guardar_aviso(SECCION, "success", mensaje)
    return True


def _quien():
    return {"id_actor": estado.usuario_id, "id_sesion": estado.sesion}


def _crear():
    nombre, email = st.session_state["alta_nombre"], st.session_state["alta_email"].strip().lower()

    def accion():
        temporal = usuarios.crear(nombre, email, st.session_state["alta_rol"], **_quien())
        estado.password_temporal = (email, temporal)

    if _hacer(accion, "Cuenta creada."):
        # Solo si salió bien: con un error se corrige lo escrito en lugar de empezar de nuevo
        st.session_state["alta_nombre"] = st.session_state["alta_email"] = ""
        st.session_state["alta_rol"] = usuarios.ROLES[0]


def formulario_de_alta():
    st.subheader("Crear una cuenta")
    with st.form("alta_usuario"):
        col_nombre, col_email, col_rol = st.columns([2, 2, 1])
        col_nombre.text_input("Nombre", key="alta_nombre", autocomplete="off")
        col_email.text_input("Correo electrónico", key="alta_email", autocomplete="off")
        col_rol.selectbox("Rol", usuarios.ROLES, key="alta_rol",
                          help="El rol admin agrega esta página: gestionar usuarios. El resto de la app es igual.")
        # Con callback, y no con el valor del botón, porque solo así se pueden vaciar los campos
        st.form_submit_button("Crear cuenta", type="primary", on_click=_crear)


def gestionar(cuentas):
    """
    Args:
        cuentas (list): las que se pueden gestionar, es decir, todas menos la propia
    """
    st.subheader("Gestionar una cuenta")
    if not cuentas:
        st.caption("Todavía no hay otras cuentas. La propia se maneja desde «Mi cuenta».")
        return
    por_id = {c["id"]: c for c in cuentas}
    elegida = st.selectbox(
        "Cuenta", list(por_id), index=None, key="cuenta_elegida", placeholder="Elegir una cuenta",
        format_func=lambda id_usuario: f"{por_id[id_usuario]['nombre']} ({por_id[id_usuario]['email']})",
        help="La propia cuenta no aparece: nadie puede desactivarse ni cambiarse el rol.",
    )
    if elegida is not None:
        _acciones(por_id[elegida])


def _acciones(cuenta):
    # Las claves llevan el id: un diálogo pendiente nunca puede terminar actuando sobre otra cuenta
    id_usuario, email, correo = cuenta["id"], cuenta["email"], _correo(cuenta["email"])
    otro_rol = next(rol for rol in usuarios.ROLES if rol != cuenta["rol"])

    def cambiar_rol():
        _hacer(lambda: usuarios.cambiar_rol(id_usuario, otro_rol, **_quien()),
               f"{correo} ahora tiene el rol {otro_rol}. Lo ve al volver a iniciar sesión.")

    def activar():
        _hacer(lambda: usuarios.cambiar_activo(id_usuario, True, **_quien()), f"{correo} puede volver a entrar.")

    def desactivar():
        _hacer(lambda: usuarios.cambiar_activo(id_usuario, False, **_quien()), f"{correo} ya no puede entrar.")

    def restablecer():
        def accion():
            estado.password_temporal = (email, usuarios.restablecer_password(id_usuario, **_quien()))
        _hacer(accion, "Contraseña restablecida.")

    with st.container(horizontal=True):
        st.button(f"Cambiar rol a {otro_rol}", key=f"rol_{id_usuario}", icon=":material/badge:", on_click=cambiar_rol)
        boton_con_confirmacion(
            "Restablecer contraseña", key=f"restablecer_{id_usuario}", icon=":material/lock_reset:",
            titulo="Restablecer contraseña",
            mensaje=f"La contraseña actual de {correo} deja de servir y se genera una temporal.",
            confirmar="Restablecer", al_confirmar=restablecer,
        )
        if cuenta["activo"]:
            boton_con_confirmacion(
                "Desactivar cuenta", key=f"desactivar_{id_usuario}", icon=":material/person_off:",
                titulo="Desactivar cuenta",
                mensaje=f"{correo} no va a poder iniciar sesión. Si tiene una abierta, sigue hasta que la cierre. "
                        "Sus datos no se borran y la cuenta se puede volver a activar.",
                confirmar="Desactivar", al_confirmar=desactivar,
            )
        else:
            st.button("Activar cuenta", key=f"activar_{id_usuario}", icon=":material/person:", on_click=activar)
