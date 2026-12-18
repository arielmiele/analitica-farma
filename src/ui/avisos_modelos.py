"""
Aviso de los modelos de un benchmarking que no se pudieron guardar o cargar.
"""
import streamlit as st


def mostrar_modelos_con_error(resultados) -> None:
    # Un aviso por motivo: cuando falla la firma, suele fallar la de todos
    motivos = {}
    for modelo in (resultados or {}).get("modelos_exitosos", []):
        nombre = modelo.get("nombre", "Modelo sin nombre")
        if "error_serializacion" in modelo:
            st.warning(f"**{nombre}** se entrenó, pero no quedó guardado. {modelo['error_serializacion']}")
        if "error_carga" in modelo:
            motivos.setdefault(modelo["error_carga"], []).append(nombre)
    for motivo, nombres in motivos.items():
        st.warning(f"No disponible: **{', '.join(nombres)}**. {motivo}")
