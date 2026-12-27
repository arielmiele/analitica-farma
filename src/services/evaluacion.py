"""
Caso de uso: abrir y evaluar un benchmarking ya entrenado.
Las páginas se redibujan a cada interacción: aquí solo se audita lo que ocurre una vez.
"""
import numpy as np

from src.audit.logger import log_audit
from src.database import modelos_db
from src.modelos import diagnostico_modelo, entrenador, evaluador, modelo_serializer


def _auditar(accion: str, id_entidad, detalles: str, usuario, id_sesion: str) -> None:
    log_audit(
        usuario=usuario,
        accion=accion,
        entidad="Evaluar_Modelos",
        id_entidad=id_entidad,
        detalles=detalles,
        id_sesion=id_sesion,
    )


def benchmarkings_anteriores(id_usuario: int | None, usuario, id_sesion: str) -> list:
    return evaluador.obtener_ultimos_benchmarkings(
        limite=5, id_usuario=id_usuario, id_sesion=id_sesion, usuario=usuario
    )


def historial_ejecuciones(id_usuario: int | None) -> list:
    return modelos_db.obtener_historial_ejecuciones(id_usuario=id_usuario, limit=20)


def abrir_benchmarking(id_benchmarking: int, usuario, id_sesion: str):
    """Trae un benchmarking guardado con sus modelos cargados, o None si no existe."""
    _auditar("CARGAR_BENCHMARKING", id_benchmarking, f"Cargando benchmarking ID: {id_benchmarking}",
             usuario, id_sesion)
    try:
        resultados = entrenador.obtener_benchmarking_por_id(
            int(id_benchmarking), usuario=usuario, id_sesion=id_sesion
        )
        if resultados:
            diagnostico_modelo.diagnosticar_objetos_modelo(resultados, id_sesion=id_sesion, usuario=usuario)
    except Exception as e:
        _auditar("ERROR_CARGAR_BENCHMARKING", id_benchmarking,
                 f"Error al cargar benchmarking ID {id_benchmarking}: {e}", usuario, id_sesion)
        raise
    return resultados


def cargar_modelos(resultados: dict, usuario, id_sesion: str):
    """
    Reconstruye los modelos solo si todavía están serializados.

    Returns:
        tuple: (resultados, True si hubo que cargarlos)
    """
    pendientes = any(
        "modelo_serializado" in m and "modelo_objeto" not in m
        for m in resultados.get("modelos_exitosos") or []
    )
    if not pendientes:
        return resultados, False
    resultados = modelo_serializer.deserializar_modelos_benchmarking(
        resultados, usuario=usuario, id_sesion=id_sesion
    )
    diagnostico_modelo.diagnosticar_objetos_modelo(resultados, id_sesion=id_sesion, usuario=usuario)
    return resultados, True


def registrar_evaluacion(resultados: dict, nombre_modelo: str, usuario, id_sesion: str) -> None:
    """Un evento la primera vez que se mira cada modelo de un benchmarking."""
    evaluados = resultados.setdefault("modelos_evaluados", [])
    if nombre_modelo in evaluados:
        return
    evaluados.append(nombre_modelo)
    _auditar("EVALUAR_MODELO", nombre_modelo, f"Evaluación del modelo {nombre_modelo}", usuario, id_sesion)


def registrar_error(accion: str, nombre_modelo: str, detalles: str, usuario, id_sesion: str) -> None:
    _auditar(accion, nombre_modelo, detalles, usuario, id_sesion)


def datos_de_prueba(resultados: dict, modelo: dict) -> dict | None:
    """
    Lo necesario para graficar un modelo sobre los datos de prueba.

    Returns:
        None si el modelo no está cargado: sin él no hay predicciones que mostrar.
        Si no, X_test, y_test, y_pred, clases (las etiquetas), nombres (cómo se llaman, para mostrar)
        y y_prob (None en regresión o si no hay probabilidades).
    """
    if "modelo_objeto" not in modelo:
        return None
    X_test = np.asarray(resultados["X_test"], dtype=float)  # en Supabase un faltante vuelve como None
    y_test = np.asarray(resultados["y_test"])
    estimador = modelo["modelo_objeto"]
    # Las del modelo, una por columna de predict_proba: el test puede no tenerlas todas.
    # Un regresor no tiene classes_
    clases = getattr(estimador, "classes_", np.unique(y_test))
    y_pred = estimador.predict(X_test)
    # La matriz de confusión tiene una fila por cada clase real o predicha: el modelo puede
    # predecir una que no está en el test, y sus nombres tienen que coincidir con las filas
    etiquetas_matriz = np.unique(np.concatenate([y_test, y_pred]))
    datos = {
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred,
        "clases": clases,
        "nombres": _nombres_de_clases(clases, resultados.get("clases")),
        "etiquetas_matriz": etiquetas_matriz,
        "nombres_matriz": _nombres_de_clases(etiquetas_matriz, resultados.get("clases")),
        "y_prob": None,
    }
    if resultados["tipo_problema"] == "clasificacion" and hasattr(estimador, "predict_proba"):
        datos["y_prob"] = estimador.predict_proba(X_test)
    return datos


def _nombres_de_clases(clases, originales) -> list[str]:
    """
    Cómo se llama cada etiqueta. El benchmarking codifica el objetivo como 0, 1, 2…, y guarda los
    nombres originales en ese orden; sin ellos (benchmarkings anteriores) se muestra la etiqueta.
    """
    if not originales:
        return [str(c) for c in clases]
    return [str(originales[int(c)]) for c in clases]


def modelos_a_comparar(resultados: dict, nombres: list) -> dict:
    """{nombre: {'modelo': objeto}} de los elegidos que están cargados."""
    return {
        m["nombre"]: {"modelo": m["modelo_objeto"]}
        for m in resultados["modelos_exitosos"]
        if m["nombre"] in nombres and "modelo_objeto" in m
    }
