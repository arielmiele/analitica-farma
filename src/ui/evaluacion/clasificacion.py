"""Gráficos de un modelo de clasificación."""
import streamlit as st

from src.modelos import evaluador, graficos_clasificacion, graficos_comparacion, interpretaciones, tablas
from src.state.estado import estado
from src.ui import pestanas
from src.ui.evaluacion import general
from src.ui.graficos import mostrar_figura

_NORMALIZACIONES = {
    "Sin normalizar": None,
    "Normalizar por filas": "true",
    "Normalizar por columnas": "pred",
    "Normalizar por total": "all",
}


def mostrar(resultados: dict, modelo: dict) -> None:
    mostrar_figura(
        graficos_comparacion.grafico_metricas(modelo["metricas"], tablas.metricas_de(resultados), "clasificacion"),
        alt=f"Métricas principales de {modelo['nombre']}",
    )
    general.requisitos(resultados, modelo)
    datos = general.datos_para_graficar(resultados, modelo)
    if datos is None:
        return
    pestanas.mostrar(
        {
            "Matriz de Confusión": lambda: _matriz(datos, modelo),
            "Curva ROC": lambda: _curva_roc(datos, modelo),
            "Precision-Recall": lambda: _curva_precision_recall(datos, modelo),
            "Comparar Modelos": lambda: _comparacion(resultados, datos, modelo),
        },
        clave="pestana_clasificacion",
    )


def _contexto() -> dict:
    return {"id_sesion": estado.sesion, "usuario": estado.usuario}


def _matriz(datos: dict, modelo: dict) -> None:
    col1, col2 = st.columns([2, 1])
    clases = datos["nombres_matriz"]
    etiquetas = datos["etiquetas_matriz"]
    with col1:
        normalizar = _NORMALIZACIONES[
            st.selectbox(
                "Tipo de normalización:", options=list(_NORMALIZACIONES), index=0,
                key="matriz_normalizacion", persist_state="session",
            )
        ]
        figura = graficos_clasificacion.generar_matriz_confusion(
            datos["y_test"], datos["y_pred"], clases=clases, normalizar=normalizar,
            etiquetas=etiquetas, titulo=f"Matriz de Confusión - {modelo['nombre']}", **_contexto(),
        )
        general.mostrar_y_descargar(
            figura, "Descargar matriz de confusión", f"matriz_confusion_{modelo['nombre']}.png",
            alt=f"Aciertos y errores de {modelo['nombre']} en cada clase",
        )
    with col2:
        # El texto habla de aciertos, errores, precisión y recall: solo tienen sentido con conteos,
        # aunque el gráfico muestre proporciones
        conteos = evaluador.calcular_matriz_confusion_detallada(
            datos["y_test"], datos["y_pred"], etiquetas=etiquetas, **_contexto()
        )
        st.markdown(interpretaciones.generar_interpretacion_matriz_confusion(conteos, clases))
        if normalizar:
            st.caption("El texto usa conteos; el gráfico muestra proporciones.")


def _sin_curva(datos: dict) -> bool:
    """Avisa si no hay nada que trazar, o qué clases se quedan sin curva."""
    if datos["y_prob"] is None:
        st.warning("El modelo no calcula probabilidades: no se puede trazar esta curva.")
        return True
    posiciones = evaluador.posiciones_con_curva(datos["y_test"], datos["clases"])
    if not posiciones:
        _avisar_una_sola_clase()
        return True
    if len(datos["clases"]) > 2:
        sin_curva = [n for i, n in enumerate(datos["nombres"]) if i not in posiciones]
        if sin_curva:
            st.caption(f"Sin curva para {', '.join(sin_curva)}: no hay casos en los datos de prueba.")
    return False


def _avisar_una_sola_clase() -> None:
    st.warning("Los datos de prueba no tienen casos de las dos clases: no se puede trazar esta curva.")


def _curva_roc(datos: dict, modelo: dict) -> None:
    if _sin_curva(datos):
        return
    col1, col2 = st.columns([2, 1])
    with col1:
        figura = graficos_clasificacion.generar_curva_roc(
            datos["y_test"], datos["y_prob"], etiquetas=datos["clases"], clases=datos["nombres"],
            titulo=f"Curva ROC - {modelo['nombre']}", **_contexto(),
        )
        general.mostrar_y_descargar(
            figura, "Descargar curva ROC", f"curva_roc_{modelo['nombre']}.png",
            alt=f"Cuánto separa {modelo['nombre']} las clases según el umbral",
        )
    with col2:
        curvas = evaluador.calcular_curvas_roc_completas(
            datos["y_test"], datos["y_prob"], datos["clases"], **_contexto()
        )
        auc = curvas["auc_promedio" if curvas["es_multiclase"] else "auc_valor"]
        st.markdown(interpretaciones.generar_interpretacion_curva_roc(float(auc)))


def _curva_precision_recall(datos: dict, modelo: dict) -> None:
    if _sin_curva(datos):
        return
    figura = graficos_clasificacion.generar_curva_precision_recall(
        datos["y_test"], datos["y_prob"], etiquetas=datos["clases"], clases=datos["nombres"],
        titulo=f"Curva Precision-Recall - {modelo['nombre']}", **_contexto(),
    )
    general.mostrar_y_descargar(
        figura, "Descargar curva Precision-Recall", f"curva_pr_{modelo['nombre']}.png",
        alt=f"Precisión de {modelo['nombre']} a medida que detecta más casos",
    )


def _comparacion(resultados: dict, datos: dict, modelo: dict) -> None:
    if len(datos["clases"]) > 2:
        st.info("La comparación de curvas ROC solo está disponible en clasificación binaria.")
        return
    if not evaluador.posiciones_con_curva(datos["y_test"], datos["clases"]):
        _avisar_una_sola_clase()
        return
    modelos = general.modelos_elegidos(resultados, modelo["nombre"])
    if modelos is None:
        return
    figura = graficos_clasificacion.comparar_modelos_roc(
        modelos, datos["X_test"], datos["y_test"],
        titulo="Comparación de Modelos - Curva ROC", **_contexto(),
    )
    general.mostrar_y_descargar(
        figura, "Descargar comparación", "comparacion_modelos_roc.png",
        alt="Cuánto separa las clases cada modelo elegido",
    )
