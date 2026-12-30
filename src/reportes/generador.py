"""
Módulo: generador.py
Responsabilidad: armar el reporte PDF con sus secciones y guardar sus metadatos.
"""
import re
from datetime import datetime

from src.config.fechas import ahora_utc, legible
from src.database.reportes_db import guardar_reporte
from src.reportes import ficha, secciones
from src.reportes.pdf import _PDF


def generar_reporte_completo(
    calidad_datos: dict,
    benchmarking: dict,
    modelo_seleccionado: dict,
    interpretabilidad: dict,
    nombre_dataset: str,
    usuario: str,
    id_sesion: str,
    imagenes: dict | None = None,
) -> dict:
    """
    Genera un reporte PDF con resultados, gráficos y recomendaciones.

    Args:
        calidad_datos: métricas de calidad (estructura de analizador.py)
        benchmarking: resultados de entrenamiento (resultados_benchmarking)
        modelo_seleccionado: recomendación final (modelo_recomendado)
        interpretabilidad: datos SHAP (de 09_Explicar_Modelo.py)
        nombre_dataset: nombre del dataset analizado
        usuario: usuario que ejecuta el análisis
        id_sesion: sesión en la que se genera, para la auditoría
        imagenes: dict opcional con imágenes extra

    Returns:
        dict: {'nombre_archivo': str, 'pdf_bytes': bytes}
    """
    momento = ahora_utc()
    fecha_str = datetime.fromisoformat(momento).strftime("%Y%m%d_%H%M%S")
    fecha_legible = legible(momento)
    nombre_base = re.sub(r"\.csv$", "", nombre_dataset, flags=re.IGNORECASE)
    nombre_archivo = f"Reporte_{nombre_base}_{fecha_str}.pdf"

    pdf = _PDF()
    pdf.set_meta(usuario=usuario, fecha=fecha_legible, id_sesion=id_sesion)
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    secciones.portada(pdf, nombre_dataset, usuario, fecha_legible)
    secciones.calidad(pdf, calidad_datos)
    pdf.ln(4)
    secciones.modelos_evaluados(pdf, benchmarking, usuario)
    pdf.ln(4)
    secciones.modelo_elegido(pdf, modelo_seleccionado)
    pdf.ln(4)
    secciones.interpretabilidad_shap(pdf, interpretabilidad, usuario, imagenes)
    pdf.ln(4)
    secciones.conclusiones(pdf, calidad_datos, benchmarking)
    pdf.ln(4)
    ficha.reproducibilidad(pdf, benchmarking, modelo_seleccionado)

    pdf_bytes = bytes(pdf.output())
    return {"nombre_archivo": nombre_archivo, "pdf_bytes": pdf_bytes}


# Los datos y los modelos ya están en el entrenamiento guardado: el reporte lo señala con su id
_NO_SE_COPIA = {
    "X_train", "X_test", "y_train", "y_test",
    "modelo_objeto", "modelo_serializado", "firma", "tiene_modelo_objeto", "codificacion",
}


def _sin_datos_ni_modelos(valor):
    """Copia de `valor` sin lo que no hace falta guardar con el reporte, a cualquier profundidad."""
    if isinstance(valor, dict):
        return {k: _sin_datos_ni_modelos(v) for k, v in valor.items() if k not in _NO_SE_COPIA}
    if isinstance(valor, list):
        return [_sin_datos_ni_modelos(v) for v in valor]
    return valor


def guardar_reporte_local(
    nombre_archivo: str,
    tipo: str,
    usuario: str,
    id_benchmarking: int | None,
    id_dataset: str,
    resultados: dict,
    id_sesion: str,
) -> str:
    """
    Guarda los metadatos y resultados del reporte; el PDF no se guarda.
    `id_benchmarking` es None si el entrenamiento no se pudo guardar.
    """
    return guardar_reporte(
        nombre_archivo=nombre_archivo,
        tipo=tipo,
        id_usuario=usuario,
        id_sesion=id_sesion,
        id_benchmarking=id_benchmarking,
        id_dataset=id_dataset,
        resultados=_sin_datos_ni_modelos(resultados),
    )
