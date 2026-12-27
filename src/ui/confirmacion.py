"""Acciones que borran: primero abren un diálogo que dice qué se va a borrar."""
import streamlit as st


def boton_con_confirmacion(etiqueta, *, key, titulo, mensaje, confirmar, al_confirmar, pedir=True, **opciones):
    """Un st.button (las **opciones son suyas) cuya acción pasa por `confirmar_accion`."""
    confirmar_accion(
        st.button(etiqueta, key=key, **opciones),
        key=key, titulo=titulo, mensaje=mensaje, confirmar=confirmar, al_confirmar=al_confirmar, pedir=pedir,
    )


def confirmar_accion(pulsado, *, key, titulo, mensaje, confirmar, al_confirmar, pedir=True):
    """
    Separada del botón para los st.form, que solo admiten st.form_submit_button. Hay que
    llamarla en cada ejecución, se haya pulsado o no: si no, el diálogo se pierde.

    Args:
        pulsado (bool): lo que devolvió el botón que pide la acción
        pedir (bool): con False no hay nada que perder y la acción corre directo, sin diálogo
        al_confirmar (callable): la acción. Después se redibuja la página, así que sus
            mensajes tienen que quedar con estado.guardar_aviso
    """
    # El pedido queda en la sesión para que el diálogo siga abierto al pulsar sus botones
    pendiente = f"pendiente_{key}"

    def cerrar():
        st.session_state.pop(pendiente, None)

    if pulsado:
        if not pedir:
            al_confirmar()
            st.rerun()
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


def mensaje_de_descarte(que_cambia, pasos):
    """
    Texto del diálogo cuando una acción descarta trabajo hecho.

    Args:
        que_cambia (str): la acción, en infinitivo («Cargar otro dataset»)
        pasos (list): los `Paso` ya hechos que se pierden, de `flujo.trabajo_hecho_desde`
    """
    lista = ", ".join(p.titulo.lower() for p in pasos)
    return f"{que_cambia} descarta lo que se hizo después: {lista}. Hay que volver a hacerlo."
