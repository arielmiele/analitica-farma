"""Gráficos de un modelo de clasificación."""
import numpy as np
import streamlit as st

from src.modelos import evaluador, graficos_clasificacion, graficos_comparacion, interpretaciones
from src.state.estado import estado
from src.ui.evaluacion import general
from src.ui.graficos import mostrar_figura

_NORMALIZACIONES = {
    "Sin normalizar": None,
    "Normalizar por filas": "true",
    "Normalizar por columnas": "pred",
    "Normalizar por total": "all",
}


def mostrar(resultados: dict, modelo: dict) -> None:
    mostrar_figura(graficos_comparacion.grafico_metricas(modelo["metricas"], "clasificacion"))
    general.requisitos(resultados, modelo)
    datos = general.datos_para_graficar(resultados, modelo)
    if datos is None:
        return
    matriz, roc, precision_recall, comparar = st.tabs(
        ["Matriz de Confusión", "Curva ROC", "Precision-Recall", "Comparar Modelos"]
    )
    with matriz:
        _matriz(datos, modelo)
    with roc:
        _curva_roc(datos, modelo)
    with precision_recall:
        _curva_precision_recall(datos, modelo)
    with comparar:
        _comparacion(resultados, datos, modelo)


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
            figura, "Descargar matriz de confusión", f"matriz_confusion_{modelo['nombre']}.png"
        )
    with col2:
        # El texto habla de aciertos, errores, precisión y recall: solo tienen sentido con conteos,
        # aunque el gráfico muestre proporciones
        conteos = evaluador.calcular_matriz_confusion_detallada(
            datos["y_test"], datos["y_pred"], etiquetas=etiquetas
        )
        st.markdown(interpretaciones.generar_interpretacion_matriz_confusion(conteos, clases))
        if normalizar:
            st.caption("El texto usa conteos; el gráfico muestra proporciones.")


def _sin_probabilidades(datos: dict) -> bool:
    if datos["y_prob"] is None:
        st.warning("El modelo no calcula probabilidades: no se puede trazar esta curva.")
        return True
    return False


def _curva_roc(datos: dict, modelo: dict) -> None:
    if _sin_probabilidades(datos):
        return
    col1, col2 = st.columns([2, 1])
    with col1:
        figura = graficos_clasificacion.generar_curva_roc(
            datos["y_test"], datos["y_prob"], clases=datos["nombres"],
            multi_clase=len(np.unique(datos["y_test"])) > 2,
            titulo=f"Curva ROC - {modelo['nombre']}", **_contexto(),
        )
        general.mostrar_y_descargar(figura, "Descargar curva ROC", f"curva_roc_{modelo['nombre']}.png")
    with col2:
        curvas = evaluador.calcular_curvas_roc_completas(datos["y_test"], datos["y_prob"], datos["clases"])
        auc = curvas["auc_promedio" if curvas["es_multiclase"] else "auc_valor"]
        st.markdown(interpretaciones.generar_interpretacion_curva_roc(float(auc)))


def _curva_precision_recall(datos: dict, modelo: dict) -> None:
    if _sin_probabilidades(datos):
        return
    figura = graficos_clasificacion.generar_curva_precision_recall(
        datos["y_test"], datos["y_prob"], clases=datos["nombres"],
        multi_clase=len(np.unique(datos["y_test"])) > 2,
        titulo=f"Curva Precision-Recall - {modelo['nombre']}", **_contexto(),
    )
    general.mostrar_y_descargar(
        figura, "Descargar curva Precision-Recall", f"curva_pr_{modelo['nombre']}.png"
    )


def _comparacion(resultados: dict, datos: dict, modelo: dict) -> None:
    modelos = general.modelos_elegidos(resultados, modelo["nombre"])
    if modelos is None:
        return
    figura = graficos_clasificacion.comparar_modelos_roc(
        modelos, datos["X_test"], datos["y_test"],
        titulo="Comparación de Modelos - Curva ROC", **_contexto(),
    )
    general.mostrar_y_descargar(figura, "Descargar comparación", "comparacion_modelos_roc.png")
