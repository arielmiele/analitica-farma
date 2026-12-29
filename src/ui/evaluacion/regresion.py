"""Gráficos de un modelo de regresión."""
import streamlit as st

from src.modelos import evaluador, graficos_comparacion, graficos_regresion, interpretaciones, tablas
from src.state.estado import estado
from src.ui import pestanas
from src.ui.evaluacion import general
from src.ui.graficos import mostrar_figura


def mostrar(resultados: dict, modelo: dict) -> None:
    mostrar_figura(
        graficos_comparacion.grafico_metricas(modelo["metricas"], tablas.metricas_de(resultados), "regresion"),
        alt=f"Métricas principales de {modelo['nombre']}",
    )
    general.requisitos(resultados, modelo)
    datos = general.datos_para_graficar(resultados, modelo)
    if datos is None:
        return
    pestanas.mostrar(
        {
            "Gráfico de Residuos": lambda: _residuos(datos, modelo),
            "Comparación de Distribuciones": lambda: _distribuciones(datos, modelo),
            "Comparar Modelos": lambda: _comparacion(resultados, datos, modelo),
        },
        clave="pestana_regresion",
    )


def _contexto() -> dict:
    return {"id_sesion": estado.sesion, "usuario": estado.usuario}


def _residuos(datos: dict, modelo: dict) -> None:
    col1, col2 = st.columns([2, 1])
    with col1:
        figura = graficos_regresion.generar_grafico_residuos(
            datos["y_test"], datos["y_pred"],
            titulo=f"Análisis de Residuos - {modelo['nombre']}", **_contexto(),
        )
        general.mostrar_y_descargar(
            figura, "Descargar gráfico de residuos", f"residuos_{modelo['nombre']}.png",
            alt=f"Errores de {modelo['nombre']}: diferencia entre lo real y lo predicho",
        )
    with col2:
        try:
            st.markdown(interpretaciones.generar_interpretacion_residuos(
                datos["y_test"] - datos["y_pred"], datos["y_pred"]
            ))
        except Exception as e:
            general.informar_error("ERROR_CALCULO_RESIDUOS", modelo, "Error al calcular residuos", e)


def _distribuciones(datos: dict, modelo: dict) -> None:
    try:
        figura = graficos_regresion.comparar_distribuciones(
            datos["y_test"], datos["y_pred"],
            titulo=f"Comparación de Distribuciones - {modelo['nombre']}", **_contexto(),
        )
        general.mostrar_y_descargar(
            figura, "Descargar comparación de distribuciones", f"distribuciones_{modelo['nombre']}.png",
            alt=f"Valores reales frente a los predichos por {modelo['nombre']}",
        )
    except Exception as e:
        general.informar_error(
            "ERROR_VISUALIZACIONES", modelo, "Error al generar visualización de distribuciones", e
        )


def _comparacion(resultados: dict, datos: dict, modelo: dict) -> None:
    modelos = general.modelos_elegidos(resultados, modelo["nombre"])
    if modelos is None:
        return
    try:
        comparacion = evaluador.generar_datos_grafico_comparacion_regresion(
            modelos, datos["X_test"], datos["y_test"], **_contexto()
        )
        general.mostrar_y_descargar(
            graficos_comparacion.grafico_predicciones(comparacion),
            "Descargar comparación", "comparacion_modelos_regresion.png",
            alt="Qué tan cerca de los valores reales predice cada modelo elegido",
        )
        st.subheader("Métricas comparativas")
        st.dataframe(
            evaluador.comparar_metricas_regresion(modelos, datos["X_test"], datos["y_test"], **_contexto()),
            alt="Errores y R² de cada modelo elegido",
        )
    except Exception as e:
        general.informar_error("ERROR_COMPARACION_MODELOS", modelo, "Error al comparar modelos", e)
