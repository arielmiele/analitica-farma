"""Gráficos de barras y distribuciones para comparar modelos y mirar la variable objetivo."""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def grafico_clases(y: pd.Series, variable: str):
    fig, ax = plt.subplots(figsize=(8, 4))
    y.value_counts().plot(kind="bar", ax=ax)
    ax.set_title(f"Distribución de clases - {variable}")
    ax.set_xlabel("Clase")
    ax.set_ylabel("Conteo")
    return fig


def grafico_valores(y: pd.Series, variable: str):
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(y, kde=True, ax=ax)
    ax.set_title(f"Distribución de valores - {variable}")
    ax.set_xlabel(variable)
    ax.set_ylabel("Frecuencia")
    return fig


def grafico_ranking(modelos: list, metrica: str, etiqueta: str, descendente: bool):
    """Barras horizontales con el valor de una métrica en cada modelo."""
    nombres_valores = sorted(
        ((m["nombre"], m["metricas"][metrica]) for m in modelos),
        key=lambda par: par[1],
        reverse=descendente,
    )
    nombres = [nombre for nombre, _ in nombres_valores]
    valores = [valor for _, valor in nombres_valores]

    fig, ax = plt.subplots(figsize=(10, 6))
    barras = ax.barh(nombres, valores, color="green" if descendente else "red")
    for barra, valor in zip(barras, valores, strict=True):
        ax.text(barra.get_width() + 0.01, barra.get_y() + barra.get_height() / 2, f"{valor:.4f}", va="center")
    ax.set_title(f"Comparación de modelos por {etiqueta}")
    ax.set_xlabel(etiqueta)
    fig.tight_layout()
    return fig
