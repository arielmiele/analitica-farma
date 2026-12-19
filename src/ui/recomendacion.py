"""Vistas de la página de recomendación."""
from datetime import datetime

import streamlit as st

from src.modelos import graficos_comparacion, tablas
from src.services import recomendacion as servicio
from src.state.estado import estado
from src.ui.graficos import mostrar_figura

_AYUDA = """
### Recomendación de Modelo

Esta página analiza los resultados del benchmarking y recomienda el mejor modelo
para su conjunto de datos basado en diversas métricas.

**Beneficios:**
- Recomendación automática basada en múltiples criterios
- Selección personalizada según sus necesidades específicas
- Documentación y justificación de la elección
- Persistencia de la selección para futuros análisis

Puede aceptar la recomendación o seleccionar manualmente otro modelo.
"""

_CRITERIOS = {
    "clasificacion": {
        "accuracy": "Accuracy (Precisión global)",
        "f1": "F1-Score (Balance entre precisión y exhaustividad)",
        "precision": "Precision (Exactitud de los positivos)",
        "recall": "Recall (Capacidad de encontrar todos los positivos)",
    },
    "regresion": {
        "r2": "R² (Coeficiente de determinación)",
        "rmse": "RMSE (Error cuadrático medio)",
        "mae": "MAE (Error absoluto medio)",
        "mse": "MSE (Error cuadrático medio sin raíz)",
    },
}

_MOTIVO = "Este modelo ha sido recomendado porque tiene "
_JUSTIFICACIONES = {
    "accuracy": "la mayor precisión global (accuracy) entre todos los modelos evaluados. "
                "Esto significa que clasifica correctamente la mayor proporción de instancias.",
    "f1": "el mejor equilibrio entre precisión y exhaustividad (F1-Score), lo que lo hace "
          "especialmente adecuado para conjuntos de datos desbalanceados.",
    "precision": "la mayor precisión en sus predicciones positivas, minimizando los falsos positivos, "
                 "lo que es importante cuando el costo de un falso positivo es alto.",
    "recall": "la mayor capacidad para encontrar todos los casos positivos (recall), minimizando los "
              "falsos negativos, lo que es crucial cuando no queremos perder ningún caso positivo.",
    "r2": "el mayor coeficiente de determinación (R²), lo que indica que explica la mayor proporción "
          "de la varianza en los datos.",
    "rmse": "el menor error cuadrático medio (RMSE), lo que significa que sus predicciones están más "
            "cerca de los valores reales, con una penalización mayor para errores grandes.",
    "mae": "el menor error absoluto medio (MAE), lo que significa que sus predicciones están más cerca "
           "de los valores reales en términos absolutos, sin penalizar especialmente los errores grandes.",
    "mse": "el menor error cuadrático medio (MSE), lo que significa que sus predicciones minimizan la "
           "suma de los errores al cuadrado.",
}


def ayuda() -> None:
    with st.expander("ℹ️ Acerca de esta página", expanded=False):
        st.markdown(_AYUDA)


def elegir_criterio(tipo_problema: str) -> str:
    st.subheader("🎯 Criterios de recomendación")
    tipo = "clasificacion" if tipo_problema == "clasificacion" else "regresion"
    opciones = _CRITERIOS[tipo]
    return st.radio(
        "Seleccione el criterio para recomendar el mejor modelo:",
        options=list(opciones),
        format_func=opciones.get,
        index=0,
        key=f"criterio_{tipo}",
        persist_state="session",
    )


def pedir(criterio: str, resultados: dict) -> None:
    with st.spinner("Analizando modelos..."):
        try:
            recomendacion = servicio.recomendar(criterio, resultados, estado.usuario, estado.sesion)
        except Exception as e:  # el servicio ya lo auditó
            st.error(f"❌ Error al obtener recomendación: {e}")
            return
    estado.registrar_recomendacion(recomendacion)
    st.success("✅ Recomendación completada con éxito.")
    mostrar(recomendacion, resultados)


def _metricas_principales(tipo_problema: str, metricas: dict) -> None:
    if tipo_problema == "clasificacion":
        st.metric("Accuracy", f"{metricas['accuracy']:.4f}")
        st.metric("F1-Score", f"{metricas['f1']:.4f}")
    else:
        st.metric("R²", f"{metricas['r2']:.4f}")
        st.metric("RMSE", f"{metricas['rmse']:.4f}")


def _seleccionar(
    nombre: str, comentarios: str, resultados: dict, criterio: str, alternativo: bool = False
) -> None:
    try:
        resultado = servicio.seleccionar(
            nombre, comentarios, resultados, estado.usuario, estado.sesion, alternativo
        )
    except Exception as e:  # el servicio ya lo auditó
        st.error(f"❌ Error al seleccionar modelo: {e}")
        return
    if resultado.get("exito"):
        _guardar_eleccion(nombre, resultados, criterio)
        st.success(f"✅ {resultado['mensaje']}")
    else:
        st.error(f"❌ Error al seleccionar modelo: {resultado.get('error')}")


def _guardar_eleccion(nombre: str, resultados: dict, criterio: str) -> None:
    modelos = resultados["modelos_exitosos"]
    estado.elegir_modelo({
        "modelo_recomendado": next(m for m in modelos if m["nombre"] == nombre),
        "criterio_usado": criterio,
        "tipo_problema": resultados["tipo_problema"],
        "variable_objetivo": resultados["variable_objetivo"],
        "total_modelos_evaluados": len(modelos),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })


def mejor_del_benchmarking(resultados: dict) -> None:
    """Lo que se muestra mientras no se pidió una recomendación."""
    st.info("ℹ️ Presione el botón para obtener una recomendación personalizada, o vea el mejor modelo del benchmarking a continuación.")
    mejor = resultados.get("mejor_modelo")
    if not mejor:
        return
    st.subheader("🏆 Mejor modelo del benchmarking")
    col1, col2 = st.columns(2)
    with col1:
        st.write(f"**Modelo:** {mejor['nombre']}")
        st.write(f"**Tipo de problema:** {resultados['tipo_problema'].capitalize()}")
        st.write(f"**Variable objetivo:** {resultados['variable_objetivo']}")
    with col2:
        _metricas_principales(resultados["tipo_problema"], mejor["metricas"])
    if st.button("✅ Seleccionar este modelo"):
        _seleccionar(
            mejor["nombre"], "Seleccionado automáticamente como mejor modelo del benchmarking.", resultados,
            "mejor del benchmarking",
        )


def mostrar(recomendacion: dict, resultados: dict) -> None:
    if recomendacion.get("error"):
        st.error(f"❌ Error: {recomendacion['error']}")
        return
    modelo = recomendacion["modelo_recomendado"]
    _ficha(recomendacion, modelo)

    st.subheader("📊 Comparación con otros modelos")
    tabla = tablas.tabla_recomendacion(recomendacion, resultados)
    st.dataframe(tabla)
    st.subheader("📈 Visualización")
    mostrar_figura(graficos_comparacion.grafico_por_modelo(tabla, recomendacion["tipo_problema"]))

    _acciones(recomendacion, modelo, tabla["Modelo"].tolist(), resultados)
    _proximos_pasos()


def _ficha(recomendacion: dict, modelo: dict) -> None:
    st.subheader("🏆 Modelo recomendado")
    col1, col2 = st.columns(2)
    with col1:
        st.write(f"**Modelo:** {modelo['nombre']}")
        st.write(f"**Tipo de problema:** {recomendacion['tipo_problema'].capitalize()}")
        st.write(f"**Variable objetivo:** {recomendacion['variable_objetivo']}")
        st.write(f"**Criterio usado:** {recomendacion['criterio_usado']}")
    with col2:
        _metricas_principales(recomendacion["tipo_problema"], modelo["metricas"])
    st.subheader("📝 Justificación")
    justificacion = _JUSTIFICACIONES.get(recomendacion["criterio_usado"])
    if justificacion:
        st.write(_MOTIVO + justificacion)


def _acciones(recomendacion: dict, modelo: dict, nombres: list, resultados: dict) -> None:
    st.subheader("⚙️ Acciones")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("✅ Seleccionar este modelo recomendado", type="primary"):
            _seleccionar(
                modelo["nombre"], f"Seleccionado con criterio: {recomendacion['criterio_usado']}", resultados,
                recomendacion["criterio_usado"],
            )
    with col2:
        otro = st.selectbox("O seleccione otro modelo:", options=nombres, index=0)
        comentarios = st.text_area("Comentarios sobre su selección:", height=100)
        if st.button("Seleccionar modelo alternativo"):
            _seleccionar(otro, comentarios, resultados, "elección del usuario", alternativo=True)


def _proximos_pasos() -> None:
    st.subheader("⏩ Próximos pasos")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🔙 Volver a Evaluar Modelos", width="stretch"):
            st.switch_page("pages/Machine Learning/06_Evaluar_Modelos.py")
    with col2:
        if st.button("🧠 Explicar Modelo", width="stretch"):
            st.switch_page("pages/Machine Learning/09_Explicar_Modelo.py")
