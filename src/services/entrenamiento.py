"""
Caso de uso: entrenar un benchmarking y recuperar el último.
Entrena solo cuando se lo llaman: no hay caché, así que redibujar una página no repite nada.
"""
import pandas as pd

from src.config.fechas import ahora_utc
from src.audit.logger import log_audit
from src.modelos import codificacion, configurador, entrenador, preprocesamiento
from src.modelos.modelo_serializer import huella_datos


def plan_de_entrenamiento(
    df: pd.DataFrame,
    seleccion: list,
    objetivo: str,
    tipo_problema: str,
    test_size: float,
    metrica_cv: str,
) -> dict:
    """
    Fija con qué se va a entrenar. No guarda DataFrames: solo metadatos.

    Returns:
        dict: tipo_problema, test_size, var_objetivo, config y columnas_fecha
    """
    if seleccion:
        columnas = [c for c in seleccion if c in df.columns and c != objetivo]
    else:
        columnas = [c for c in df.columns if c != objetivo]
    return {
        "tipo_problema": tipo_problema,
        "test_size": test_size,
        "var_objetivo": objetivo,
        "config": {
            "tipo_problema": tipo_problema,
            "variable_objetivo": objetivo,
            "variables_predictoras": columnas,
            "test_size": test_size,
            "metrica_cv": metrica_cv,
            "timestamp": ahora_utc(),
        },
        "columnas_fecha": preprocesamiento.detectar_columnas_fecha(df[columnas]),
    }


def entrenar(
    df: pd.DataFrame, plan: dict, id_usuario: int, usuario, id_sesion: str, al_avanzar=None, nombre_dataset=None
):
    """
    Guarda la configuración y entrena los modelos según el plan.
    `al_avanzar(hechos, total, texto)` es opcional y se llama antes de cada modelo.
    `nombre_dataset` es el archivo cargado, para el historial.

    Returns:
        tuple: (resultados del benchmarking, qué se hizo con las columnas de fecha)
    """
    objetivo = plan["var_objetivo"]
    config = plan["config"]

    def auditar(accion, detalles):
        log_audit(
            usuario=usuario,
            accion=accion,
            entidad="Entrenar_Modelos",
            id_entidad=objetivo or "N/A",
            detalles=detalles,
            id_sesion=id_sesion,
        )

    try:
        X = df[config["variables_predictoras"]].copy()
        y = df[objetivo]
        columnas_fecha = plan.get("columnas_fecha", [])
        opcion_fecha = plan.get("opcion_fecha", preprocesamiento.FECHAS_CONVERTIR)
        # Antes de tratar las fechas: tiene que describir las columnas como vienen en el archivo
        codificada = codificacion.aprender(
            X, sin_usar=columnas_fecha if opcion_fecha == preprocesamiento.FECHAS_ELIMINAR else ()
        )
        X, fechas = preprocesamiento.tratar_fechas(X, columnas_fecha, opcion_fecha)
        configurador.guardar_configuracion_modelo(
            config, id_usuario=usuario, id_sesion=id_sesion, usuario=usuario
        )
        auditar("INICIAR_BENCHMARKING", f"Iniciando benchmarking de modelos para {objetivo}")
        resultados = entrenador.ejecutar_benchmarking(
            X, y,
            tipo_problema=plan["tipo_problema"],
            test_size=plan["test_size"],
            usuario=usuario,
            id_sesion=id_sesion,
            id_usuario=id_usuario,
            metrica_cv=config["metrica_cv"],
            predictoras=config["variables_predictoras"],
            al_avanzar=al_avanzar,
            huella_origen=huella_de_origen(df, config["variables_predictoras"], objetivo),
            nombre_dataset=nombre_dataset,
            fechas={"opcion": opcion_fecha, "columnas": columnas_fecha} if columnas_fecha else None,
            codificacion=codificada,
        )
    except Exception as e:
        auditar("ERROR_BENCHMARKING", f"Error al ejecutar benchmarking: {e}")
        raise
    auditar(
        "BENCHMARKING_COMPLETADO",
        f"Benchmarking completado con {len(resultados['modelos_exitosos'])} modelos exitosos",
    )
    return resultados, fechas


def ultimo_benchmarking(id_usuario: int | None):
    """El último que entrenó este usuario, o None."""
    return entrenador.obtener_ultimo_benchmarking(id_usuario=id_usuario)


def huella_de_origen(df: pd.DataFrame, predictoras, objetivo) -> str:
    """
    Identifica los datos tal como están cargados, antes de tratar las fechas: así se puede
    comparar sin saber qué opción se eligió al entrenar. El orden de selección no importa.
    """
    return huella_datos(df[sorted(predictoras, key=str)], df[objetivo])


def es_de_esta_configuracion(benchmarking: dict, df: pd.DataFrame, objetivo, tipo_problema, predictoras) -> bool:
    """
    Si un entrenamiento guardado salió de estos mismos datos y configuración. Los guardados
    sin huella no se pueden comprobar y no cuentan.
    """
    entrenadas = benchmarking.get("predictoras_seleccionadas") or benchmarking.get("columnas_originales") or []
    return (
        benchmarking.get("variable_objetivo") == objetivo
        and benchmarking.get("tipo_problema") == tipo_problema
        and set(entrenadas) == set(predictoras)
        and benchmarking.get("huella_origen") == huella_de_origen(df, predictoras, objetivo)
    )
