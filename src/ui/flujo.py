"""
Encabezado y cierre de cada paso: dónde se está y cómo seguir o volver. Las reglas
(qué necesita cada paso) están en src/state/flujo.py.

Los botones del pie siguen el orden y la numeración del menú, sin saltear pasos;
para omitir los opcionales hay un botón aparte. El menú lateral tiene además «Continuar».
"""
import streamlit as st

from src.state import flujo

# Lo que hay que hacer para dar el paso por hecho; sirve para explicar qué falta
_QUE_FALTA = {
    "cargar": "cargar un dataset",
    "validar": "validar los datos",
    "configurar": "confirmar la configuración de los datos",
    "entrenar": "entrenar los modelos",
    "recomendar": "recomendar o elegir un modelo",
}


def _etiqueta(paso):
    return f"{flujo.numero(paso.id)}. {paso.titulo}" + (" (opcional)" if paso.opcional else "")


def abrir_paso(id_paso, si_falta=None):
    """
    Dibuja el título con su posición. Si falta un paso previo, lo dice, ofrece ir a él
    y detiene la página.

    Args:
        si_falta (callable): algo que mostrar antes de detenerse, para lo que la página
            ofrecía aun sin el paso previo (por ejemplo, abrir un entrenamiento anterior)
    """
    datos = flujo.paso(id_paso)
    st.caption(f"Paso {flujo.numero(id_paso)} de {len(flujo.PASOS)}" + (" · opcional" if datos.opcional else ""))
    st.title(datos.titulo)
    falta = flujo.faltante(id_paso)
    if falta:
        st.info(f"Primero hay que {_QUE_FALTA[falta.id]}.", icon=":material/lock:")
        if st.button(f"Ir a {_etiqueta(falta)} →", key="ir_al_paso_previo", type="primary"):
            st.switch_page(falta.pagina)
        if si_falta:
            si_falta()
        st.stop()


def cerrar_paso(id_paso):
    """Pie de la página: el paso anterior y el siguiente, y cómo omitir los opcionales."""
    st.divider()
    previo, proximo = flujo.contiguo(id_paso, -1), flujo.contiguo(id_paso, +1)
    izquierda, derecha = st.columns(2)
    with izquierda:
        if previo and st.button(f"← {_etiqueta(previo)}", key="anterior", width="stretch"):
            st.switch_page(previo.pagina)
    with derecha:
        if proximo:
            _boton_siguiente(proximo)
    _omitir_opcionales(id_paso, proximo)


def _boton_siguiente(proximo):
    falta = flujo.faltante(proximo.id)
    if st.button(
        f"{_etiqueta(proximo)} →", key="siguiente", type="secondary" if proximo.opcional else "primary",
        disabled=falta is not None, width="stretch",
    ):
        st.switch_page(proximo.pagina)
    if falta:
        st.caption(f"Para seguir falta {_QUE_FALTA[falta.id]}.")


def _omitir_opcionales(id_paso, proximo):
    """Desde un paso opcional, o antes de uno, un atajo al próximo paso obligatorio."""
    if proximo is None or not proximo.opcional:
        return
    destino = flujo.siguiente(id_paso)
    if destino and not flujo.faltante(destino.id):
        if st.button(f"Omitir lo opcional: ir a {_etiqueta(destino)} →", key="omitir", width="stretch"):
            st.switch_page(destino.pagina)
