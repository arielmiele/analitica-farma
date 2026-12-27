"""
Componentes de UI para visualización de explicaciones de modelos (SHAP).
Solo lógica de presentación, sin cálculos de negocio.
"""
import streamlit as st
import matplotlib.pyplot as plt
import shap
from src.config.ajustes import SEMILLA
from src.ui import pestanas
from src.ui.graficos import mostrar_figura

def _resumen(valores, shap_values, clase=None):
    """Summary plot de una matriz filas x variables."""
    figura = plt.figure(figsize=(8, 4))
    # rng explícito: la dispersión vertical de los puntos queda igual en cada dibujo y SHAP no avisa
    # que dejará de usar la semilla global
    shap.summary_plot(
        valores, shap_values.data, feature_names=shap_values.feature_names, show=False, rng=SEMILLA
    )
    # SHAP dibuja en gris los valores faltantes, pero detrás de los demás puntos y quedan tapados.
    # Son los únicos sin escala de colores
    for puntos in figura.axes[0].collections:
        if puntos.get_array() is None:
            puntos.set_zorder(4)
    de_la_clase = "" if clase is None else f" para la clase «{clase}»"
    mostrar_figura(figura, alt=f"Cómo empuja cada variable las predicciones{de_la_clase}")
    plt.close(figura)


def mostrar_grafico_importancias(importancias, shap_values, clases=None, minoritaria=0):
    """
    Muestra gráficos de importancia de features usando SHAP y matplotlib en Streamlit.
    Args:
        importancias: DataFrame con importancia media de cada feature
        shap_values: Objeto SHAP values, con los datos explicados
        clases (list): Nombres de las clases; None en regresión
        minoritaria (int): Clase que se detalla en binaria
    """
    st.subheader("Gráfico de Importancia de Variables (SHAP)")
    st.dataframe(importancias, hide_index=True, alt="Importancia media de cada variable")

    # Gráfico de barras de importancias
    fig, ax = plt.subplots(figsize=(8, 4))
    importancias.plot.bar(x='feature', y='importance', ax=ax, legend=False)
    ax.set_ylabel('Importancia media (|SHAP|)')
    ax.set_xlabel('Variable')
    ax.set_title('Importancia de variables según SHAP')
    plt.xticks(rotation=45, ha='right')
    mostrar_figura(fig, alt="Variables ordenadas por cuánto influyen en las predicciones")
    plt.close(fig)

    # Gráfico summary plot de SHAP
    st.subheader("SHAP Summary Plot")
    valores = shap_values.values
    if valores.ndim == 2:
        _resumen(valores, shap_values)
    elif len(clases) == 2:
        st.caption(f"Probabilidad de la clase «{clases[minoritaria]}»")
        _resumen(valores[:, :, minoritaria], shap_values, clases[minoritaria])
    else:
        pestanas.mostrar(
            {
                clase: lambda indice=indice, clase=clase: _resumen(valores[:, :, indice], shap_values, clase)
                for indice, clase in enumerate(clases)
            },
            clave="pestana_clase_explicada",
        )
