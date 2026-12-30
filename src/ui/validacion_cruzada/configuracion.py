"""Qué modelo se analiza y con cuántas particiones."""
import streamlit as st

from src.modelos import criterios, diagnostico_ajuste

_AYUDA = f"""
### Validación cruzada

Muestra si un modelo va a funcionar con datos nuevos tan bien como con los que ya vio.

**Cómo funciona:** los datos de entrenamiento se dividen en partes iguales (*folds*). El modelo se entrena
con todas menos una y se mide con la que quedó afuera, hasta que cada parte se usó una vez para medir. Los datos
de prueba no se usan.

**Qué puede mostrar:**
- **Sobreajuste (overfitting):** le va mucho mejor con los datos que vio que con los demás; memorizó detalles que
  no se repiten. La diferencia es la *brecha*: más de {diagnostico_ajuste.BRECHA_MODERADA:.2f} es moderada
  y más de {diagnostico_ajuste.BRECHA_ALTA:.2f}, alta.
- **Subajuste (underfitting):** le va mal con los dos; es demasiado simple o faltan variables.
- **Equilibrado:** le va bien con los dos y la brecha es chica.

**Qué se puede elegir:**
- **Folds:** más partes dan un puntaje más estable, pero tardan más.
- **Puntos de la curva:** con cuántas cantidades de filas se prueba, para ver si sumar datos ayudaría.

**Por qué importa:** en un proceso farmacéutico, un modelo sobreajustado puede acertar en los lotes conocidos y fallar
en el próximo.
"""


def ayuda() -> None:
    with st.expander("Acerca de esta página", icon=":material/info:", expanded=False):
        st.markdown(_AYUDA)


def elegir(resultados: dict) -> tuple | None:
    """
    Returns:
        tuple: (modelo, {'cv_folds', 'n_puntos'}), o None (avisando) si no hay modelos
    """
    modelos = {m["nombre"]: m for m in resultados.get("modelos_exitosos", [])}
    if not modelos:
        st.warning("No hay modelos entrenados disponibles para analizar.")
        return None
    col1, col2, col3 = st.columns(3)
    nombre = col1.selectbox(
        "Modelo a analizar:", options=list(modelos), key="modelo_a_analizar", persist_state="session"
    )
    folds = col2.slider(
        "Folds (particiones):", min_value=3, max_value=10, value=5, key="cv_folds", persist_state="session"
    )
    puntos = col3.slider(
        "Puntos de la curva de aprendizaje:", min_value=5, max_value=20, value=10,
        key="cv_puntos", persist_state="session",
    )
    metrica = criterios.etiqueta(criterios.metrica_del_entrenamiento(resultados))
    st.caption(f"Métrica: {metrica}, la del entrenamiento.")
    return modelos[nombre], {"cv_folds": folds, "n_puntos": puntos}
