"""
Explicar modelo: calcula la explicación SHAP al pedirla, la guarda en el estado y la dibuja desde ahí.

Así volver a la página, o tocar otro control, no recalcula (tarda minutos) ni repite la auditoría.
"""
import streamlit as st

from src.audit.logger import log_audit
from src.modelos.explicador import (
    alcance_explicacion,
    clases_explicadas,
    importancias_por_variable,
    obtener_importancias_shap,
    tamano_muestra,
)
from src.modelos.preprocesamiento import preparar_datos_para_ml
from src.state.estado import estado
from src.ui.evaluacion.carga import asegurar_modelos
from src.ui.explicacion import mostrar_grafico_importancias
from src.ui.progreso import barra_de_progreso

_INTERPRETACION = """
**Interpretación de los resultados:**

- Las variables en la parte superior del gráfico son las más influyentes.
- El summary plot muestra cómo los valores de cada variable afectan la predicción (color azul: valores bajos, rojo: altos).
- Los puntos grises son filas donde faltaba ese valor: el modelo lo completa con la media de los datos de entrenamiento.
- Si una variable esperada no es importante, conviene revisar la calidad de los datos o el entrenamiento.
- Esta información sirve para validar, ajustar o comunicar el modelo.
"""


def _auditar_error(modelo_id, detalles):
    log_audit(
        usuario=estado.usuario,
        accion="ERROR_EXPLICACION",
        entidad="explicar_modelo",
        id_entidad=modelo_id,
        detalles=detalles,
        id_sesion=estado.sesion,
    )


def calcular(modelo_id, X, y):
    """
    Calcula la explicación del modelo y la guarda en `estado.explicacion_vista`.

    Returns:
        bool: True si quedó guardada; si no, ya mostró el motivo.
    """
    # El entrenamiento de la sesión, no el último de la base: puede ser otro, o no haberse guardado
    benchmarking = asegurar_modelos(estado.resultados_benchmarking)
    entrenado = next(m for m in benchmarking["modelos_exitosos"] if m["nombre"] == modelo_id)
    if "modelo_objeto" not in entrenado:
        motivo = entrenado.get("error_carga") or entrenado.get("error_serializacion") or "Volver a entrenar."
        st.error(f"No se pudo cargar el modelo {modelo_id}: {motivo}")
        _auditar_error(modelo_id, f"No se pudo cargar el modelo: {motivo}")
        return False
    if X is None or X.empty:
        st.error("No se pudieron cargar los datos de entrada. Verificar el dataset y volver a intentar.")
        _auditar_error(modelo_id, "No se pudieron cargar los datos de entrada para explicación.")
        return False
    try:
        return _calcular_y_guardar(modelo_id, entrenado["modelo_objeto"], X, y, benchmarking)
    except Exception as e:
        st.error(f"Error al calcular las importancias SHAP: {e}")
        _auditar_error(modelo_id, f"Error al calcular importancias SHAP: {str(e)}")
        return False


def _calcular_y_guardar(modelo_id, modelo, X, y, benchmarking):
    X_pre = preparar_datos_para_ml(X, id_sesion=estado.sesion, usuario=estado.usuario)
    # Las columnas con que se entrenó, ya preprocesadas
    feature_names = benchmarking.get("columnas_entrenamiento")

    # Se comparan las columnas elegidas, no las codificadas (linea_sur no es una elección)
    avisos = []
    usadas = benchmarking.get("predictoras_seleccionadas")
    vars_sesion = estado.variables_predictoras
    if usadas and vars_sesion and set(usadas) != set(vars_sesion):
        avisos.append(
            f"La selección actual de predictores **difiere** de la que usó el modelo "
            f"(`{'`, `'.join(usadas)}`). La explicación se calcula con las del entrenamiento. "
            "Para explicar la nueva selección, **volver a entrenar**."
        )
    if not feature_names:
        st.warning("No se pudo determinar las variables usadas en el entrenamiento. Hay que volver a entrenar el modelo.")
        return False
    try:
        X_pre = X_pre[feature_names]
    except KeyError as e:
        st.warning(f"No se pudieron filtrar las variables predictoras: {e}. Verificar que el dataset tenga las mismas columnas que el modelo.")
        _auditar_error(modelo_id, f"Error al filtrar variables predictoras: {str(e)}")
        return False

    muestra = tamano_muestra(modelo, len(X_pre))
    if muestra:
        st.info(
            f"El dataset tiene {len(X_pre):,} filas. SHAP utilizará una muestra de {muestra:,} "
            "para el cálculo. Esto puede tardar 1-3 minutos.",
            icon=":material/warning:",
        )
    with barra_de_progreso("Preparando el cálculo SHAP...", con_tiempo_restante=True) as al_avanzar:
        importancias, shap_values = obtener_importancias_shap(
            modelo, X_pre, id_sesion=estado.sesion, usuario=estado.usuario, al_avanzar=al_avanzar
        )
    clases, minoritaria, alcance = None, 0, ""
    if shap_values.values.ndim == 3:  # clasificación: un valor por clase
        clases, minoritaria = clases_explicadas(modelo, y, benchmarking.get("clases"))
        alcance = alcance_explicacion(clases, minoritaria)

    estado.invalidar("explicacion")
    estado.interpretabilidad = {
        'importancias': importancias_por_variable(importancias),
        'shap_values': shap_values.tolist() if hasattr(shap_values, 'tolist') else shap_values,
        'columnas': list(X_pre.columns),
        'modelo_id': modelo_id,
        'alcance': alcance,
        'usuario': estado.usuario,
        'id_sesion': estado.sesion,
    }
    estado.explicacion_vista = {
        "modelo_id": modelo_id,
        "importancias": importancias,
        "shap_values": shap_values,
        "clases": clases,
        "minoritaria": minoritaria,
        "alcance": alcance,
        "avisos": avisos,
    }
    log_audit(
        usuario=estado.usuario,
        accion="EXPLICACION_SHAP",
        entidad="explicar_modelo",
        id_entidad=modelo_id,
        detalles=f"Explicación SHAP generada para modelo {modelo_id}",
        id_sesion=estado.sesion,
    )
    return True


def mostrar(modelo_id):
    """Dibuja la explicación guardada, si es del modelo que se está explicando."""
    vista = estado.explicacion_vista
    if not vista or vista["modelo_id"] != modelo_id:
        return
    for aviso in vista["avisos"]:
        st.warning(aviso)
    if vista["alcance"]:
        st.info(vista["alcance"])
    mostrar_grafico_importancias(
        vista["importancias"], vista["shap_values"], vista["clases"], vista["minoritaria"]
    )
    st.success("Explicación generada correctamente.")
    st.info(_INTERPRETACION, icon=":material/search:")
