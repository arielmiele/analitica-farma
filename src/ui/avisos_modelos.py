"""
Aviso de los modelos de un benchmarking que no se pudieron guardar o cargar.
"""
import streamlit as st


def mostrar_modelos_con_error(resultados) -> None:
    for modelo in (resultados or {}).get("modelos_exitosos", []):
        nombre = modelo.get("nombre", "Modelo sin nombre")
        if "error_serializacion" in modelo:
            st.warning(f"**{nombre}** se entrenó, pero no quedó guardado. {modelo['error_serializacion']}")
        if "error_carga" in modelo:
            st.warning(f"**{nombre}** no está disponible. {modelo['error_carga']}")
