"""Vistas de la página de recomendación."""
import streamlit as st

from src.modelos import criterios, graficos_comparacion, tablas
from src.services import recomendacion as servicio
from src.state.estado import estado
from src.ui.avisos import mostrar_avisos
from src.ui.avisos_modelos import mostrar_entrenamiento_anterior
from src.ui.graficos import mostrar_figura

_AYUDA = """
### Recomendar modelo

Analiza los resultados del entrenamiento y recomienda el mejor modelo según el criterio elegido.
Los criterios se calculan por validación cruzada con los datos de entrenamiento; los de prueba solo informan el resultado.

**Qué permite:**
- Recomendación automática según un criterio
- Elegir otro modelo si hay motivos para preferirlo, explicando cuáles
- Dejar documentada y justificada la elección
- Conservar la elección para los pasos siguientes

Se puede usar el recomendado o elegir otro modelo. Para elegir otro hay que escribir el motivo.
"""

_DESCRIPCIONES = {
    "f1_macro": "equilibrio entre precision y recall, con todas las clases por igual",
    "balanced_accuracy": "promedio de los aciertos de cada clase",
    "accuracy": "proporción total de aciertos",
    "precision_macro": "cuánto se acierta al predecir cada clase",
    "r2": "cuánta variación de los datos explica",
    "rmse": "error típico, penaliza más los errores grandes",
    "mae": "error absoluto medio",
}

_MOTIVO = "En la validación cruzada, este modelo tiene "
_JUSTIFICACIONES = {
    "f1_macro": "el mayor F1 macro: el mejor equilibrio entre precision y recall, con el mismo peso para todas "
                "las clases. Es adecuado con clases desbalanceadas, porque ignorar la minoritaria baja el puntaje.",
    "balanced_accuracy": "la mayor balanced accuracy: acierta más en promedio en cada clase, sin que la más "
                         "frecuente tape a las demás. Importa cuando no se quiere pasar por alto ninguna clase.",
    "accuracy": "la mayor proporción de aciertos. Con clases desbalanceadas puede ser alta aunque casi no "
                "reconozca la clase minoritaria.",
    "precision_macro": "la mayor precision macro: cuando predice una clase, es el que más acierta, con el mismo "
                       "peso para todas. Importa cuando una falsa alarma es costosa.",
    "r2": "el mayor coeficiente de determinación (R²): explica la mayor proporción de la variación de los datos.",
    "rmse": "la menor raíz del error cuadrático medio (RMSE): sus predicciones están más cerca de los valores "
            "reales, con una penalización mayor para los errores grandes.",
    "mae": "el menor error absoluto medio (MAE): sus predicciones están más cerca de los valores reales, sin "
           "penalizar especialmente los errores grandes.",
}


def ayuda() -> None:
    with st.expander("Acerca de esta página", icon=":material/info:", expanded=False):
        st.markdown(_AYUDA)


def elegir_criterio(resultados: dict) -> str | None:
    """El criterio elegido, o None si ningún modelo tiene puntaje de validación cruzada."""
    mostrar_entrenamiento_anterior(resultados)
    opciones = criterios.disponibles(resultados)
    if not opciones:
        return None
    del_entrenamiento = criterios.metrica_del_entrenamiento(resultados)
    return st.radio(
        "Criterio para recomendar el mejor modelo:",
        options=list(opciones),
        format_func=lambda clave: f"{opciones[clave]} ({_DESCRIPCIONES[clave]})",
        index=list(opciones).index(del_entrenamiento) if del_entrenamiento in opciones else 0,
        # Una clave por métrica de entrenamiento: al cambiarla, vuelve a proponer la nueva
        key=f"criterio_{resultados['tipo_problema']}_{del_entrenamiento}",
        persist_state="session",
    )


def pedir(criterio: str, resultados: dict) -> None:
    with st.spinner("Analizando modelos..."):
        try:
            recomendacion = servicio.recomendar(criterio, resultados, estado.usuario, estado.sesion)
        except Exception as e:  # el servicio ya lo auditó
            st.error(f"Error al obtener recomendación: {e}")
            return
    estado.registrar_recomendacion(recomendacion)
    estado.guardar_aviso("recomendacion", "success", "Recomendación completada con éxito.")
    mostrar_avisos("recomendacion")
    mostrar(recomendacion, resultados)


def anterior(recomendacion: dict, resultados: dict) -> None:
    """La recomendación ya pedida, al redibujar o volver a la página."""
    if not mostrar_avisos("recomendacion"):  # recién pedida: no es «la última», es esta
        st.info("Mostrando la última recomendación realizada.")
    mostrar(recomendacion, resultados)


def modelo_elegido(hueco) -> None:
    """Qué modelo se está usando, aunque lo de abajo muestre el mejor o el recomendado."""
    eleccion = estado.modelo_elegido
    if eleccion:
        hueco.info(
            f"Modelo elegido: **{eleccion['modelo_recomendado']['nombre']}** · "
            f"criterio: {eleccion['criterio_usado']}",
            icon=":material/check_circle:",
        )


def _metricas_principales(resultados: dict, modelo: dict, metrica: str) -> None:
    for etiqueta, valor in tablas.resumen_de_modelo(modelo, metrica, resultados).items():
        st.metric(etiqueta, valor)


def _seleccionar(
    nombre: str, comentarios: str, resultados: dict, criterio: str, alternativo: bool = False
) -> None:
    try:
        resultado = servicio.seleccionar(
            nombre, comentarios, criterio, resultados, usuario=estado.usuario,
            id_usuario=estado.usuario_id or 1, id_sesion=estado.sesion, alternativo=alternativo,
        )
    except Exception as e:  # el servicio ya lo auditó
        st.error(f"Error al seleccionar modelo: {e}")
        return
    estado.elegir_modelo(resultado["eleccion"])
    # Como aviso y no con st.success: app.py redibuja al cambiar el menú y lo borraría
    estado.guardar_aviso("eleccion", "success", resultado["mensaje"])
    if resultado["aviso"]:
        estado.guardar_aviso("eleccion", "warning", resultado["aviso"])


def mejor_del_benchmarking(resultados: dict) -> None:
    """Lo que se muestra mientras no se pidió una recomendación."""
    mejor = resultados.get("mejor_modelo")
    if not mejor:
        _sin_mejor_modelo(resultados)
        return
    st.info("Obtener la recomendación según un criterio, o usar directamente el mejor modelo del entrenamiento.")
    st.subheader(":material/trophy: Mejor modelo del benchmarking")
    col1, col2 = st.columns(2)
    with col1:
        st.write(f"**Modelo:** {mejor['nombre']}")
        st.write(f"**Elegido por:** {criterios.nombre_de_la_regla(resultados)}")
    with col2:
        _metricas_principales(resultados, mejor, criterios.metrica_del_entrenamiento(resultados))
    if not estado.modelo_final:
        st.caption("Para continuar hay que obtener una recomendación o usar este modelo.")
    if st.button("Usar este modelo", icon=":material/check:"):
        _seleccionar(
            mejor["nombre"], "Seleccionado automáticamente como mejor modelo del benchmarking.", resultados,
            "mejor del benchmarking",
        )
    mostrar_avisos("eleccion")


def _sin_mejor_modelo(resultados: dict) -> None:
    nombres = [m["nombre"] for m in resultados["modelos_exitosos"]]
    if not nombres:
        st.warning("Ningún modelo se pudo entrenar: no hay nada para recomendar.")
        return
    st.warning(
        "Ningún modelo tiene puntaje de validación cruzada, así que no se puede recomendar uno. "
        "Se puede elegir a mano, con las métricas de prueba como referencia."
    )
    st.dataframe(tablas.tabla_benchmarking(resultados), hide_index=True, alt="Métricas de prueba de cada modelo")
    _elegir_a_mano(nombres, resultados, "Elegir un modelo:", "Usar este modelo")
    mostrar_avisos("eleccion")


def mostrar(recomendacion: dict, resultados: dict) -> None:
    if recomendacion.get("error"):
        st.error(f"Error: {recomendacion['error']}")
        return
    modelo = recomendacion["modelo_recomendado"]
    _ficha(recomendacion, modelo, resultados)

    st.subheader(":material/table_view: Comparación con otros modelos")
    tabla = tablas.tabla_recomendacion(recomendacion, resultados)
    st.caption("Puntajes de validación cruzada con los datos de entrenamiento, ordenados por el criterio elegido.")
    st.dataframe(tabla, hide_index=True, alt="Puntajes de todos los modelos, ordenados por el criterio elegido")
    mostrar_figura(
        graficos_comparacion.grafico_por_modelo(
            tabla, criterios.disponibles(resultados), recomendacion["tipo_problema"]
        ),
        alt="Puntajes de cada modelo, para compararlos",
    )

    _acciones(recomendacion, modelo, tabla["Modelo"].tolist(), resultados)


def _ficha(recomendacion: dict, modelo: dict, resultados: dict) -> None:
    st.subheader(":material/trophy: Modelo recomendado")
    col1, col2 = st.columns(2)
    with col1:
        st.write(f"**Modelo:** {modelo['nombre']}")
        st.write(f"**Criterio usado:** {recomendacion['criterio_usado']}")
    with col2:
        _metricas_principales(resultados, modelo, recomendacion["metrica"])
    st.write(_MOTIVO + _JUSTIFICACIONES[recomendacion["metrica"]])


def _acciones(recomendacion: dict, modelo: dict, nombres: list, resultados: dict) -> None:
    st.subheader(":material/how_to_reg: Decisión: qué modelo usar")
    st.caption(
        "La decisión queda registrada en la auditoría. Sin confirmar ninguna, la explicación y el reporte "
        "usan el modelo recomendado."
    )
    recomendado = modelo["nombre"]
    # Sin el recomendado: elegirlo acá lo registraría como un cambio respecto de sí mismo
    otros = [nombre for nombre in nombres if nombre != recomendado]
    opciones = {"recomendado": f"Usar el recomendado: {recomendado}"}
    if otros:
        opciones["otro"] = "Usar otro modelo"
    opcion = st.radio("Modelo a usar:", list(opciones), format_func=opciones.get, key="decision_modelo")

    nombre, motivo = recomendado, ""
    if opcion == "otro":
        nombre = st.selectbox("Otro modelo:", options=otros)
        motivo = st.text_area("Motivo del cambio (obligatorio):", height=100).strip()
    if st.button(f"Confirmar {nombre}", icon=":material/check:", type="primary"):
        _confirmar(opcion, nombre, motivo, recomendacion["criterio_usado"], resultados)
    mostrar_avisos("eleccion")


def _confirmar(opcion: str, nombre: str, motivo: str, criterio: str, resultados: dict) -> None:
    if opcion != "otro":
        _seleccionar(nombre, f"Seleccionado con criterio: {criterio}", resultados, criterio)
    elif motivo:
        _seleccionar(nombre, motivo, resultados, "elección del usuario", alternativo=True)
    else:
        st.error("Para usar otro modelo hay que escribir el motivo del cambio.")


def _elegir_a_mano(nombres: list, resultados: dict, etiqueta: str, boton: str) -> None:
    elegido = st.selectbox(etiqueta, options=nombres, index=0)
    comentarios = st.text_area("Comentarios sobre la elección:", height=100)
    if st.button(boton):
        _seleccionar(elegido, comentarios, resultados, "elección del usuario", alternativo=True)
