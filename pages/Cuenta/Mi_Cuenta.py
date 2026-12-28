import streamlit as st

from src.errores import ErrorDeOperacion
from src.services import usuarios
from src.state.estado import estado
from src.ui.avisos import mostrar_avisos

st.title(":material/account_circle: Mi cuenta")
st.write(f"**{estado.usuario_nombre}** · {estado.usuario_email} · rol: {estado.usuario_rol}")

if estado.debe_cambiar_password:
    st.warning("La contraseña actual es temporal: hay que cambiarla antes de seguir.")
mostrar_avisos("cuenta")

with st.form("cambiar_password", clear_on_submit=True):
    actual = st.text_input("Contraseña actual", type="password", autocomplete="current-password")
    nueva = st.text_input(
        "Contraseña nueva", type="password", autocomplete="new-password",
        help=f"Al menos {usuarios.LARGO_MINIMO} caracteres. Una frase larga es fácil de recordar.",
    )
    repetida = st.text_input("Repetir la contraseña nueva", type="password", autocomplete="new-password")
    enviado = st.form_submit_button("Cambiar contraseña", type="primary")

if enviado:
    try:
        usuarios.cambiar_password(estado.usuario_email, actual, nueva, repetida, estado.sesion)
    except ErrorDeOperacion as e:
        st.error(str(e))
    else:
        estado.debe_cambiar_password = False
        estado.guardar_aviso("cuenta", "success", "Contraseña actualizada.")
        st.rerun()  # si era obligatorio, recién ahora se habilita el resto de la app
