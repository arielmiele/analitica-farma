"""Ejecuta el análisis a pedido y lo deja en la sesión, de donde se dibuja."""
import streamlit as st

from src.audit.logger import log_audit
from src.modelos.validacion_cruzada import (
    generar_analisis_completo_validacion_cruzada,
    verificar_datos_para_validacion,
)
from src.state.estado import estado
from src.ui.progreso import barra_de_progreso
from src.ui.validacion_cruzada import visualizacion


def mostrar(modelo: dict, opciones: dict, resultados: dict) -> None:
    if not _se_puede_analizar(modelo, resultados):
        return
    if resultados.get("X_train") is None:
        st.info(
            "Este entrenamiento es anterior y se valida con los datos de prueba, que son pocos. "
            "Entrenar de nuevo permite validar con los datos de entrenamiento."
        )
    if st.button("Ejecutar análisis", icon=":material/science:", type="primary"):
        _analizar(modelo, opciones, resultados)

    # Se dibuja siempre desde el estado: volver a la página o tocar otro control no recalcula
    guardado = estado.validacion_cruzada.get(modelo["nombre"])
    if guardado:
        visualizacion.mostrar_resultados_analisis(guardado)


def _se_puede_analizar(modelo: dict, resultados: dict) -> bool:
    # Se redibuja con cada interacción: la comprobación no audita, salvo la primera falla
    datos = verificar_datos_para_validacion(resultados, estado.sesion, estado.usuario, auditar=False)
    if not datos["datos_ok"]:
        if estado.primera_vez("VALIDACION_CRUZADA:datos_no_disponibles"):
            verificar_datos_para_validacion(resultados, estado.sesion, estado.usuario)
        st.error(datos["mensaje"])
        st.info(datos["solucion"])
        return False
    if "modelo_objeto" not in modelo:
        st.error("El modelo no está disponible para volver a entrenarlo.")
        st.info("Entrenar de nuevo, o cargar un entrenamiento con modelos guardados.")
        return False
    return True


def _analizar(modelo: dict, opciones: dict, resultados: dict) -> None:
    nombre = modelo["nombre"]
    log_audit(
        usuario=estado.usuario,
        accion="INICIO_ANALISIS_VALIDACION_CRUZADA",
        entidad="validacion_cruzada",
        id_entidad=nombre,
        detalles=f"Inicio de análisis de validación cruzada para modelo: {nombre}",
        id_sesion=estado.sesion,
    )
    verificar_datos_para_validacion(resultados, estado.sesion, estado.usuario)
    try:
        with barra_de_progreso("Preparando la validación cruzada...") as al_avanzar:
            analisis = generar_analisis_completo_validacion_cruzada(
                modelo, resultados, estado.sesion, estado.usuario, al_avanzar=al_avanzar, **opciones
            )
    except Exception as e:
        st.error(f"Error durante el análisis: {e}")
        log_audit(
            usuario=estado.usuario,
            accion="ERROR_VALIDACION_CRUZADA",
            entidad="validacion_cruzada_ui",
            id_entidad=nombre,
            detalles=str(e),
            id_sesion=estado.sesion,
        )
        return
    if "error" in analisis:  # ya auditado al calcular
        st.error(analisis["error"])
        st.info(f"**Sugerencia:** {analisis['solucion']}")
        return
    # Se descarta con el entrenamiento: estos resultados son de esos modelos
    estado.validacion_cruzada = {**estado.validacion_cruzada, nombre: analisis}
