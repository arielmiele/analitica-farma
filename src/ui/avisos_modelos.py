"""
Avisos sobre un benchmarking: modelos que no se pudieron guardar o cargar y entrenamientos con la regla vieja.
"""
import streamlit as st

from src.modelos import criterios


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


def mostrar_entrenamiento_anterior(resultados: dict) -> None:
    """Los guardados antes de ordenar por validación cruzada conservan su ganador: se dice con qué se eligió."""
    if criterios.es_anterior(resultados):
        st.info(
            f"Este entrenamiento es de una versión anterior: su mejor modelo se eligió por "
            f"{criterios.nombre_de_la_regla(resultados)}. Para elegirlo por validación cruzada y comparar "
            "con todos los criterios, volver a entrenar."
        )
