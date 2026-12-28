"""Vistas de la página de configuración de datos."""
import streamlit as st

from src.state.estado import estado
from src.ui import etiquetas


def aviso_sin_confirmar() -> None:
    """Mientras se edita una configuración ya confirmada: cuál sigue vigente y cómo volver a ella."""
    if not estado.hay_cambios_sin_confirmar:
        return
    st.warning(
        "**Hay cambios sin confirmar.** El resto de la aplicación sigue usando la configuración vigente: "
        f"{etiquetas.problema(estado.tipo_problema)}, objetivo `{estado.variable_objetivo}`, "
        f"variables predictoras: {len(estado.variables_predictoras)}.",
        icon=":material/edit_note:",
    )
    if st.button("Descartar cambios", icon=":material/undo:"):
        estado.copiar_vigente_al_borrador()
        estado.paso_configuracion = 2
        estado.configuracion_validada = True
        st.rerun()
