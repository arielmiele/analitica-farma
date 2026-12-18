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


def grafico_metricas(metricas: dict, tipo_problema: str):
    """Las métricas principales de un modelo."""
    es_clasificacion = tipo_problema == "clasificacion"
    claves = ["accuracy", "precision", "recall", "f1"] if es_clasificacion else ["r2", "mse", "rmse", "mae"]
    colores = ["green", "lightgreen", "orange", "red"] if es_clasificacion else ["green", "red", "orange", "blue"]
    valores = [metricas[c] for c in claves]

    fig, ax = plt.subplots(figsize=(10, 6))
    barras = ax.bar(claves, valores, color=colores)
    for barra, valor in zip(barras, valores, strict=True):
        ax.text(barra.get_x() + barra.get_width() / 2, barra.get_height() + 0.01, f"{valor:.4f}", ha="center")
    if es_clasificacion:
        ax.set_ylim(0, 1.1)
    ax.set_title(f"Métricas de {'clasificación' if es_clasificacion else 'regresión'}")
    ax.set_ylabel("Valor")
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    return fig


def grafico_predicciones(datos_comparacion: dict):
    """Predicho contra real de varios modelos de regresión, con la diagonal de referencia."""
    fig, ax = plt.subplots(figsize=(10, 6))
    rango = datos_comparacion["rango_referencia"]
    extremos = [rango["min"], rango["max"]]
    ax.plot(extremos, extremos, "k--", label="Predicción perfecta")
    for nombre, datos in datos_comparacion["datos_modelos"].items():
        ax.scatter(datos["x"], datos["y"], label=nombre)
    ax.set_xlabel("Valores reales")
    ax.set_ylabel("Valores predichos")
    ax.set_title("Comparación de predicciones")
    ax.legend()
    return fig
