"""
Secciones del reporte: cada función dibuja una sobre el PDF que recibe.
"""
import os
import tempfile

from src.modelos import criterios, tablas
from src.reportes.pdf import (
    _PDF,
    _agregar_imagen,
    _avisar_grafico_fallido,
    _fila,
    _grafico_barras_modelos,
    _grafico_shap,
    _s,
    _seccion,
)


def _linea(pdf: _PDF, texto: str, alto: float = 7) -> None:
    """Párrafo a lo ancho de la página."""
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(0, alto, _s(texto))


def _subtitulo(pdf: _PDF, texto: str) -> None:
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_x(pdf.l_margin)
    pdf.cell(0, 7, texto, new_x="LMARGIN", new_y="NEXT")


def _cuatro_decimales(valor) -> str:
    try:
        return f"{float(valor):.4f}"
    except (ValueError, TypeError):
        return _s(valor)


def _sin_datos(pdf: _PDF, datos) -> bool:
    """Las páginas mandan {'mensaje': ...} cuando no hay nada que mostrar."""
    if isinstance(datos, dict) and "mensaje" in datos:
        _linea(pdf, datos["mensaje"])
        return True
    return False


# ── Portada ──────────────────────────────────────────────────────────────────

def portada(pdf: _PDF, nombre_dataset: str, usuario: str, fecha_legible: str) -> None:
    pdf.set_font("Helvetica", "B", 17)
    pdf.set_text_color(30, 60, 120)
    pdf.cell(0, 12, "Reporte de Analisis de Datos Industriales", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Helvetica", "", 11)
    pdf.ln(4)
    pdf.cell(0, 7, f"Dataset: {_s(nombre_dataset)}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 7, f"Usuario: {_s(usuario)}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 7, f"Fecha: {_s(fecha_legible)}", new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(100, 120, 180)
    pdf.line(pdf.l_margin, pdf.get_y() + 3, pdf.w - pdf.r_margin, pdf.get_y() + 3)
    pdf.ln(7)


# ── 1. Calidad de datos ──────────────────────────────────────────────────────

def calidad(pdf: _PDF, calidad_datos: dict) -> None:
    _seccion(pdf, "1. Calidad de datos")
    if _sin_datos(pdf, calidad_datos):
        return
    _metricas_generales(pdf, calidad_datos.get("global", {}))
    _evaluacion_calidad(pdf, calidad_datos.get("evaluacion", {}))
    _columnas_con_nulos(pdf, calidad_datos.get("nulos_por_columna", []))


def _metricas_generales(pdf: _PDF, metricas: dict) -> None:
    if not metricas:
        return
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(0, 7, "Metricas generales:", new_x="LMARGIN", new_y="NEXT")
    for etiqueta, valor in [
        ("Filas", metricas.get("filas", "N/D")),
        ("Columnas", metricas.get("columnas", "N/D")),
        ("Nulos totales", metricas.get("nulos_totales", "N/D")),
        ("% Nulos", f"{metricas.get('porcentaje_nulos', 0):.2f}%"),
        ("Duplicados", metricas.get("duplicados", "N/D")),
        ("% Duplicados", f"{metricas.get('porcentaje_duplicados', 0):.2f}%"),
        ("Completitud", f"{metricas.get('completitud', 0):.2f}%"),
    ]:
        _fila(pdf, etiqueta, str(valor))


def _evaluacion_calidad(pdf: _PDF, evaluacion) -> None:
    if not isinstance(evaluacion, dict) or not evaluacion:
        return
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(0, 7, "Evaluacion de calidad:", new_x="LMARGIN", new_y="NEXT")
    for k, v in evaluacion.items():
        if not isinstance(v, (dict, list)):
            _fila(pdf, str(k), str(v))


def _columnas_con_nulos(pdf: _PDF, nulos_por_columna: list) -> None:
    filas = [r for r in nulos_por_columna if isinstance(r, dict) and r.get("nulos", 0) > 0]
    if not filas:
        return
    filas.sort(key=lambda r: r.get("porcentaje", 0), reverse=True)
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(0, 7, "Columnas con nulos (top 10):", new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "B", 8)
    pdf.cell(85, 6, "Columna", border=1)
    pdf.cell(40, 6, "Nulos", border=1)
    pdf.cell(45, 6, "Porcentaje", border=1, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 8)
    for fila in filas[:10]:
        pdf.set_x(pdf.l_margin)
        pdf.cell(85, 6, _s(fila.get("columna", "")), border=1)
        pdf.cell(40, 6, _s(fila.get("nulos", "")), border=1)
        pdf.cell(45, 6, f"{fila.get('porcentaje', 0):.2f}%", border=1, new_x="LMARGIN", new_y="NEXT")


# ── 2. Benchmarking ──────────────────────────────────────────────────────────

def modelos_evaluados(pdf: _PDF, benchmarking: dict, usuario: str) -> None:
    _seccion(pdf, "2. Modelos evaluados (benchmarking)")
    if _sin_datos(pdf, benchmarking):
        return
    tipo = benchmarking.get("tipo_problema", "N/D")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 7, f"Tipo de problema: {_s(tipo)}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    _tabla_modelos(pdf, benchmarking)

    try:
        img_barras = _grafico_barras_modelos(benchmarking)
        if img_barras:
            _agregar_imagen(pdf, img_barras)
    except Exception as e:
        _avisar_grafico_fallido(pdf, "comparacion de modelos", e, usuario)


def _tabla_modelos(pdf: _PDF, benchmarking: dict) -> None:
    modelos = benchmarking.get("modelos_exitosos", [])
    if not modelos:
        return
    metrica = criterios.metrica_del_entrenamiento(benchmarking)
    claves = tablas.metricas_de(benchmarking)
    mejor = (benchmarking.get("mejor_modelo") or {}).get("nombre", "")

    col_nombre = 55
    col_metrica = min(28, max(15, int(125 / (len(claves) + 1))))

    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "B", 8)
    pdf.cell(col_nombre, 6, "Modelo", border=1)
    for etiqueta in ["Val. cruzada", *claves.values()]:
        pdf.cell(col_metrica, 6, _s(etiqueta), border=1)
    pdf.ln()

    pdf.set_font("Helvetica", "", 8)
    for modelo in modelos:
        nombre = modelo.get("nombre", "")
        metricas = modelo.get("metricas", {})
        fill = nombre == mejor
        pdf.set_fill_color(*((200, 235, 200) if fill else (255, 255, 255)))
        pdf.set_x(pdf.l_margin)
        pdf.cell(col_nombre, 6, _s(nombre[:24]), border=1, fill=fill)
        puntaje = criterios.puntaje(modelo, metrica, benchmarking)
        pdf.cell(col_metrica, 6, _cuatro_decimales(puntaje[0]) if puntaje else tablas.SIN_PUNTAJE, border=1, fill=fill)
        for k in claves:
            pdf.cell(col_metrica, 6, _cuatro_decimales(metricas.get(k, "")), border=1, fill=fill)
        pdf.ln()

    pdf.ln(1)
    pdf.set_font("Helvetica", "I", 8)
    _linea(pdf, f"Orden: {criterios.nombre_de_la_regla(benchmarking)}. Val. cruzada = {criterios.etiqueta(metrica)}, "
                "media con los datos de entrenamiento. Las demás métricas son de los datos de prueba.", alto=4)
    if mejor:
        pdf.set_x(pdf.l_margin)
        pdf.cell(0, 6, f"(Fila resaltada = mejor modelo: {_s(mejor)})", new_x="LMARGIN", new_y="NEXT")


# ── 3. Modelo seleccionado ───────────────────────────────────────────────────

_NOMBRES_CV = {"cv_score_media": "Validación cruzada (media)", "cv_score_std": "Validación cruzada (desv.)"}


def modelo_elegido(pdf: _PDF, seleccion: dict) -> None:
    _seccion(pdf, "3. Modelo seleccionado")
    if _sin_datos(pdf, seleccion):
        return
    modelo = seleccion.get("modelo_recomendado", seleccion)
    if not isinstance(modelo, dict):
        _linea(pdf, str(seleccion))
        return

    _fila(pdf, "Modelo", modelo.get("nombre", seleccion.get("nombre", "N/D")))
    _fila(pdf, "Criterio de seleccion", seleccion.get("criterio_usado", "N/D"))

    justificacion = seleccion.get("justificacion", "")
    if justificacion:
        pdf.ln(2)
        _subtitulo(pdf, "Justificacion:")
        pdf.set_font("Helvetica", "", 10)
        _linea(pdf, justificacion)

    metricas = modelo.get("metricas", {})
    if isinstance(metricas, dict) and metricas:
        pdf.ln(2)
        _subtitulo(pdf, "Metricas:")
        for k, v in metricas.items():
            if not isinstance(v, (dict, list)):
                _fila(pdf, _s(_NOMBRES_CV.get(k) or f"{tablas.nombre_de_metrica(k)} (prueba)"), _cuatro_decimales(v))


# ── 4. Interpretabilidad ─────────────────────────────────────────────────────

def interpretabilidad_shap(pdf: _PDF, interpretabilidad: dict, usuario: str,
                           imagenes: dict | None = None) -> None:
    _seccion(pdf, "4. Interpretabilidad (SHAP)")
    if not _sin_datos(pdf, interpretabilidad):
        if isinstance(interpretabilidad, dict) and interpretabilidad:
            _explicacion(pdf, interpretabilidad, usuario)
        else:
            _linea(pdf, "No se ejecuto la explicacion del modelo en esta sesion.")

    if imagenes and "interpretabilidad" in imagenes:
        _agregar_imagen(pdf, imagenes["interpretabilidad"])


def _explicacion(pdf: _PDF, interpretabilidad: dict, usuario: str) -> None:
    modelo_id = interpretabilidad.get("modelo_id", "N/D")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_x(pdf.l_margin)
    encabezado = f"Modelo analizado: {modelo_id}\n{interpretabilidad.get('alcance', '')}".strip()
    pdf.multi_cell(0, 7, _s(encabezado), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    importancias = interpretabilidad.get("importancias", {})
    if isinstance(importancias, dict) and importancias:
        try:
            _insertar_grafico_shap(pdf, importancias)
        except Exception as e:
            _avisar_grafico_fallido(pdf, "importancia SHAP", e, usuario)
        _ranking_shap(pdf, importancias)


def _insertar_grafico_shap(pdf: _PDF, importancias: dict) -> None:
    """A diferencia de _agregar_imagen, ajusta el alto al espacio que queda en la página."""
    imagen = _grafico_shap(importancias, top_n=20)
    if not imagen:
        return
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp.write(imagen)
        tmp_path = tmp.name
    try:
        disponible = pdf.h - pdf.get_y() - pdf.b_margin - 18
        alto = min(120, max(60, disponible))
        pdf.image(tmp_path, x=pdf.l_margin, w=pdf.w - pdf.l_margin - pdf.r_margin, h=alto)
        pdf.ln(3)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass  # un temporal que no se puede borrar no debe tirar el reporte


def _ranking_shap(pdf: _PDF, importancias: dict) -> None:
    """Las 20 variables de mayor importancia, en texto."""
    def _magnitud(item):
        try:
            return abs(float(item[1]))
        except (ValueError, TypeError):
            return 0.0

    ordenadas = sorted(importancias.items(), key=_magnitud, reverse=True)

    pdf.set_font("Helvetica", "B", 8)
    pdf.set_x(pdf.l_margin)
    pdf.cell(0, 6, "Ranking de importancias SHAP:", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 7.5)
    for puesto, (variable, importancia) in enumerate(ordenadas[:20], 1):
        try:
            texto = f"{float(importancia):.6f}"
        except (ValueError, TypeError):
            texto = _s(importancia)
        linea = f"  {puesto:>2d}. {_s(str(variable))}  [{texto}]"
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 5, linea, new_x="LMARGIN", new_y="NEXT")
    if len(ordenadas) > 20:
        pdf.set_font("Helvetica", "I", 7)
        pdf.set_x(pdf.l_margin)
        pdf.cell(0, 5, f"(Mostrando top 20 de {len(ordenadas)} variables)", new_x="LMARGIN", new_y="NEXT")


# ── 5. Conclusiones ──────────────────────────────────────────────────────────

def conclusiones(pdf: _PDF, calidad_datos: dict, benchmarking: dict) -> None:
    _seccion(pdf, "5. Conclusiones y recomendaciones")
    pdf.set_font("Helvetica", "", 10)

    textos = [t for t in (_conclusion_calidad(calidad_datos), _conclusion_mejor_modelo(benchmarking)) if t]
    if not textos:
        textos.append("- Se completaron todas las etapas del analisis. Revise las secciones anteriores.")
    textos.append(
        "- Se recomienda validar el modelo seleccionado con nuevos datos antes de su implementacion en produccion."
    )
    for texto in textos:
        _linea(pdf, texto)


def _conclusion_calidad(calidad_datos) -> str | None:
    metricas = calidad_datos.get("global", {}) if isinstance(calidad_datos, dict) else {}
    if not metricas:
        return None
    nulos_pct = metricas.get("porcentaje_nulos", 0)
    if nulos_pct > 20:
        return (f"- El dataset presento un {nulos_pct:.1f}% de valores nulos. "
                "Se recomienda revisar la fuente de datos o aplicar tecnicas de imputacion avanzada.")
    if nulos_pct > 5:
        return (f"- El dataset presento un {nulos_pct:.1f}% de valores nulos. "
                "Se recomienda monitorear la calidad de datos en futuros ciclos.")
    completitud = metricas.get("completitud", 100)
    return f"- La completitud del dataset fue de {completitud:.1f}%, lo cual es adecuado para el analisis."


def _conclusion_mejor_modelo(benchmarking) -> str | None:
    mejor = benchmarking.get("mejor_modelo") if isinstance(benchmarking, dict) else None
    if not isinstance(mejor, dict):
        return None
    valor = criterios.valor_de_la_regla(mejor, benchmarking)
    if valor is None:
        return None
    texto = (f"- El mejor modelo fue '{mejor.get('nombre', '')}', elegido por "
             f"{criterios.nombre_de_la_regla(benchmarking)} = {valor:.4f}.")
    if criterios.es_anterior(benchmarking):  # se eligió con la prueba: es el mismo número
        return texto
    clave = criterios.metrica_de_prueba(mejor, benchmarking["regla_orden"]["metrica"], benchmarking["tipo_problema"])
    return (f"{texto} Con los datos de prueba, que no intervinieron en la elección, "
            f"{tablas.nombre_de_metrica(clave)} = {mejor['metricas'][clave]:.4f}.")
