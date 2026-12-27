"""Caso de uso: resumir la calidad del dataset para el reporte."""
import pandas as pd

from src.datos import analizador


def resumir(df: pd.DataFrame, usuario, id_sesion: str) -> dict:
    """
    Las métricas de calidad que muestra el reporte. Con datos grandes tarda segundos: se llama
    una vez por dataset y la página guarda el resultado.

    Raises:
        ErrorDeOperacion: si falla alguna parte (el analizador ya lo auditó). Es mejor no tener
            resumen que tener uno a medias.
    """
    contexto = {"id_sesion": id_sesion, "usuario": usuario}
    return {
        "global": analizador.calcular_metricas_basicas(df, **contexto),
        "evaluacion": analizador.evaluar_calidad_global(df, **contexto),
        "nulos_por_columna": analizador.analizar_nulos_por_columna(df, **contexto).to_dict(orient="records"),
        "duplicados": analizador.analizar_duplicados(df, **contexto),
        "outliers": analizador.detectar_outliers(df, **contexto),
        "estadisticas_columnas": analizador.generar_estadisticas_por_columna(df, **contexto).to_dict(orient="records"),
    }
