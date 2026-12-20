"""Botón para acciones que borran: primero abre un diálogo que dice qué se va a borrar."""
import streamlit as st


def boton_con_confirmacion(etiqueta, *, key, titulo, mensaje, confirmar, al_confirmar, **opciones):
    """
    Args:
        al_confirmar (callable): la acción. Después se redibuja la página, así que sus
            mensajes tienen que quedar con estado.guardar_aviso
        **opciones: se pasan a st.button
    """
    # El pedido queda en la sesión para que el diálogo siga abierto al pulsar sus botones
    pendiente = f"pendiente_{key}"

    def cerrar():
        st.session_state.pop(pendiente, None)

    if st.button(etiqueta, key=key, **opciones):
        st.session_state[pendiente] = True
    if not st.session_state.get(pendiente):
        return

    @st.dialog(titulo, on_dismiss=cerrar)
    def dialogo():
        st.write(mensaje)
        col_cancelar, col_confirmar = st.columns(2)
        if col_cancelar.button("Cancelar", key=f"cancelar_{key}", width="stretch"):
            cerrar()
            st.rerun()
        if col_confirmar.button(confirmar, key=f"confirmar_{key}", type="primary", width="stretch"):
            cerrar()
            al_confirmar()
            st.rerun()

    dialogo()
