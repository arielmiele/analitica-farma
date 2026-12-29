"""
Caso de uso: predecir con un archivo nuevo usando un modelo ya entrenado.

Las predicciones no se guardan en la base: se descargan, y la auditoría registra con qué archivo
(por su SHA-256) y con qué modelo se hicieron, sin copiar datos.
"""
import hashlib

import numpy as np
import pandas as pd

from src.audit.logger import log_audit
from src.datos.cargador import cargar_datos_desde_csv
from src.errores import ErrorDeOperacion
from src.modelos import codificacion
from src.services.evaluacion import nombres_de_clases


def se_puede_predecir(benchmarking: dict) -> bool:
    """Los entrenamientos anteriores a PEN-26 no guardaron cómo se codificaron sus datos."""
    return bool(benchmarking.get("codificacion"))


def columnas_necesarias(benchmarking: dict) -> dict:
    """{columna: qué se espera en ella}, para mostrar antes de subir el archivo."""
    necesarias = codificacion.necesarias(benchmarking["codificacion"], benchmarking["columnas_entrenamiento"])
    return {c["columna"]: codificacion.que_se_espera(c) for c in necesarias}


def predecir(archivo, benchmarking: dict, nombre_modelo: str, usuario, id_sesion: str) -> dict:
    """
    Args:
        archivo: el CSV subido, con `name`, `read`, `seek` y `getvalue`

    Returns:
        dict: archivo, modelo, tabla (el archivo más las columnas nuevas), columnas (cómo se llaman esas
        columnas), filas, predichas, marcadas (predichas con observaciones) y avisos
    Raises:
        ErrorDeOperacion: si el archivo o el modelo no sirven; ya queda auditado
    """
    def auditar(accion, detalles):
        log_audit(
            usuario=usuario, accion=accion, entidad="Predecir", id_entidad=archivo.name,
            detalles=detalles, id_sesion=id_sesion,
        )

    huella = hashlib.sha256(archivo.getvalue()).hexdigest()
    origen = f"modelo {nombre_modelo}, entrenamiento {benchmarking.get('id', 'sin guardar')}, SHA-256 {huella}"
    try:
        resultado = _predecir(archivo, benchmarking, nombre_modelo, usuario, id_sesion)
    except ErrorDeOperacion as e:
        auditar("ERROR_PREDICCION", f"{e} ({origen})")
        raise
    except Exception as e:
        # El mensaje de una librería puede citar valores del archivo, y la auditoría no se puede borrar
        auditar("ERROR_PREDICCION", f"{type(e).__name__} ({origen})")
        raise ErrorDeOperacion(f"No se pudo predecir: {e}") from e
    auditar(
        "PREDECIR_DATOS_NUEVOS",
        f"{resultado['filas']} filas: {resultado['predichas']} con predicción ({resultado['marcadas']} con "
        f"observaciones) y {resultado['filas'] - resultado['predichas']} sin predicción ({origen})",
    )
    return resultado


def _predecir(archivo, benchmarking, nombre_modelo, usuario, id_sesion) -> dict:
    modelo = _modelo_cargado(benchmarking, nombre_modelo)
    if not se_puede_predecir(benchmarking):
        raise ErrorDeOperacion("Este entrenamiento no guardó cómo se codificaron los datos. Volver a entrenar.")
    archivo.seek(0)
    # Todo como texto: el tipo de cada columna lo dice el entrenamiento, no el archivo nuevo
    datos, _ = cargar_datos_desde_csv(archivo, id_sesion=id_sesion, usuario=usuario, dtype=str)
    if datos.empty:
        raise ErrorDeOperacion("El archivo no tiene filas.")
    datos = datos.reset_index(drop=True)
    necesarias = columnas_necesarias(benchmarking)
    faltan = [c for c in necesarias if c not in datos.columns]
    if faltan:
        raise ErrorDeOperacion(f"Al archivo le faltan columnas que el modelo usa: {', '.join(faltan)}")
    sobran = [str(c) for c in datos.columns if c not in necesarias]

    codificado = codificacion.aplicar(
        benchmarking["codificacion"], benchmarking["columnas_entrenamiento"], benchmarking["X_train"], datos
    )
    sirven = codificado.impedimentos == ""
    predicciones, probabilidades = _calcular(modelo, codificado.matriz, sirven, benchmarking)

    tabla, columnas = datos.copy(), {}
    nuevas = {"prediccion": predicciones, "probabilidad": probabilidades, "observaciones": np.where(
        sirven, codificado.notas, [f"Sin predicción. {motivo}" for motivo in codificado.impedimentos]
    )}
    for clave, valores in nuevas.items():
        if valores is not None:
            columnas[clave] = _nombre_libre(clave, tabla.columns)
            tabla[columnas[clave]] = valores
    return {
        "archivo": archivo.name,
        "modelo": nombre_modelo,
        "tabla": tabla,
        "columnas": columnas,
        "filas": len(tabla),
        "predichas": int(sirven.sum()),
        "marcadas": int((sirven & (codificado.notas != "")).sum()),
        "avisos": codificado.avisos + (
            [f"Columnas del archivo que el modelo no usa: {', '.join(sobran)}."] if sobran else []
        ),
    }


def _modelo_cargado(benchmarking: dict, nombre: str):
    modelo = next((m for m in benchmarking["modelos_exitosos"] if m["nombre"] == nombre), None)
    if modelo is None:
        raise ErrorDeOperacion(f"El modelo {nombre} no está entre los entrenados.")
    if "modelo_objeto" not in modelo:
        motivo = modelo.get("error_carga") or modelo.get("error_serializacion") or "Volver a entrenar."
        raise ErrorDeOperacion(f"No se pudo cargar el modelo {nombre}: {motivo}")
    return modelo["modelo_objeto"]


def _calcular(modelo, matriz: np.ndarray, sirven: np.ndarray, benchmarking: dict):
    """
    Returns:
        tuple: (predicciones, probabilidad de la clase predicha), con vacíos en las filas que no sirven.
        La probabilidad es None en regresión o si el modelo no la calcula.
    """
    filas = len(matriz)
    if benchmarking["tipo_problema"] != "clasificacion":
        predicciones = np.full(filas, np.nan)
        if sirven.any():
            predicciones[sirven] = modelo.predict(matriz[sirven])
        return predicciones, None

    predicciones = pd.Series([None] * filas, dtype=object)
    probabilidades = np.full(filas, np.nan) if hasattr(modelo, "predict_proba") else None
    if sirven.any():
        predichas = modelo.predict(matriz[sirven])
        predicciones[sirven] = nombres_de_clases(predichas, benchmarking.get("clases"))
        if probabilidades is not None:
            posiciones = np.searchsorted(modelo.classes_, predichas)  # classes_ está ordenado
            todas = modelo.predict_proba(matriz[sirven])
            probabilidades[sirven] = todas[np.arange(len(predichas)), posiciones]
    return predicciones, probabilidades


def _nombre_libre(nombre: str, ocupados) -> str:
    """Sin pisar una columna del archivo, que puede ser el resultado de una predicción anterior."""
    libre, intento = nombre, 1
    while libre in ocupados:
        intento += 1
        libre = f"{nombre}_{intento}"
    return libre


def a_csv(tabla: pd.DataFrame) -> bytes:
    """Con la marca que Excel necesita para reconocer las tildes."""
    return tabla.to_csv(index=False).encode("utf-8-sig")
