"""
Piezas para armar el PDF: clase base, filas y gráficos. Compatible con fpdf2 >= 2.x.
"""
import io
import os
import tempfile
from fpdf import FPDF
from src.audit.logger import log_audit

def _s(valor) -> str:
    """Convierte un valor a string limpio, reemplazando caracteres no imprimibles."""
    if valor is None:
        return ""
    texto = str(valor)
    # Reemplazar caracteres problemáticos comunes
    reemplazos = {"á": "a", "é": "e", "í": "i", "ó": "o", "ú": "u",
                  "Á": "A", "É": "E", "Í": "I", "Ó": "O", "Ú": "U",
                  "ñ": "n", "Ñ": "N", "ü": "u", "Ü": "U"}
    for orig, rep in reemplazos.items():
        texto = texto.replace(orig, rep)
    # Eliminar caracteres fuera de ASCII básico
    return "".join(c if ord(c) < 256 else "?" for c in texto)


class _PDF(FPDF):
    """FPDF personalizado con encabezado y pie de página."""

    def set_meta(self, usuario: str, fecha: str, id_sesion: str) -> None:
        self._meta_usuario = usuario
        self._meta_id_sesion = id_sesion
        self._meta_fecha = fecha

    def footer(self):
        usuario = getattr(self, "_meta_usuario", "")
        fecha = getattr(self, "_meta_fecha", "")
        self.set_y(-12)
        self.set_font("Helvetica", "I", 7)
        self.set_text_color(150, 150, 150)
        self.cell(
            0, 5,
            f"Analitica Farma | {_s(fecha)} | Usuario: {_s(usuario)} | Pag. {self.page_no()}",
            align="C",
        )
        self.set_text_color(0, 0, 0)


def _seccion(pdf: _PDF, titulo: str) -> None:
    """Encabezado de sección con fondo azul claro."""
    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_fill_color(220, 230, 245)
    pdf.set_x(pdf.l_margin)
    pdf.cell(0, 9, _s(titulo), new_x="LMARGIN", new_y="NEXT", fill=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.ln(1)


def _fila(pdf: _PDF, etiqueta: str, valor: str,
          w_label: int = 65, w_valor: int = 115) -> None:
    """Fila de dos columnas con borde."""
    pdf.set_x(pdf.l_margin)
    x0 = pdf.get_x()
    y0 = pdf.get_y()

    pdf.set_font("Helvetica", "B", 9)
    pdf.multi_cell(w_label, 6, _s(etiqueta), border=1, new_x="RIGHT", new_y="TOP")
    y1 = pdf.get_y()

    pdf.set_xy(x0 + w_label, y0)
    pdf.set_font("Helvetica", "", 9)
    pdf.multi_cell(w_valor, 6, _s(valor), border=1, new_x="LMARGIN", new_y="NEXT")
    y2 = pdf.get_y()

    if y2 < y1:
        pdf.set_y(y1)


def _avisar_grafico_fallido(pdf, grafico: str, error: Exception, usuario: str) -> None:
    """El reporte sale igual, pero dice qué gráfico falta y el error queda auditado."""
    log_audit(
        usuario=usuario,
        accion="ERROR_GRAFICO_REPORTE",
        entidad="generador",
        id_entidad=grafico,
        detalles=f"No se pudo generar el gráfico: {error}",
        id_sesion=pdf._meta_id_sesion,
    )
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(0, 7, _s(f"No se pudo generar el grafico de {grafico}."), new_x="LMARGIN", new_y="NEXT")


def _grafico_barras_modelos(benchmarking: dict):
    """Genera PNG de barras horizontales con la métrica principal de cada modelo."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    modelos_exitosos = benchmarking.get("modelos_exitosos", [])
    if not modelos_exitosos:
        return None

    tipo = benchmarking.get("tipo_problema", "clasificacion")
    mk = "accuracy" if tipo == "clasificacion" else "r2"
    label = "Accuracy" if tipo == "clasificacion" else "R2"

    nombres, valores = [], []
    for m in modelos_exitosos:
        v = m.get("metricas", {}).get(mk)
        if v is not None:
            try:
                nombres.append(str(m.get("nombre", "?"))[:22])
                valores.append(float(v))
            except (ValueError, TypeError):
                pass

    if not nombres:
        return None

    fig, ax = plt.subplots(figsize=(9, max(2.5, len(nombres) * 0.55)))
    bars = ax.barh(nombres, valores, color="#4C8BF5", edgecolor="white")
    ax.set_xlabel(label)
    ax.set_title(f"Comparacion de modelos - {label}")
    # R2 puede ser negativo: el eje se abre hacia la izquierda con lugar para la cifra
    minimo = min(0.0, min(valores))
    margen = (1 - minimo) * 0.01
    ax.set_xlim(minimo - margen * 12 if minimo < 0 else 0, 1.05)
    ax.axvline(0, color="#888888", linewidth=0.8)
    for bar, val in zip(bars, valores, strict=True):
        ax.text(val - margen if val < 0 else val + margen, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", ha="right" if val < 0 else "left", fontsize=8)
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def _grafico_shap(importancias: dict, top_n: int = 20):
    """Genera PNG de barras horizontales con importancias SHAP (top N variables)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def _to_float(x):
        try:
            valor = abs(float(x))
        except (ValueError, TypeError):
            return 0.0
        # Por debajo de esto es ruido de redondeo; el eje lo ampliaría como si importara
        return valor if valor > 1e-9 else 0.0

    items = sorted(importancias.items(), key=lambda x: _to_float(x[1]), reverse=True)[:top_n]
    if not items:
        return None

    nombres = [str(v)[:45] for v, _ in reversed(items)]
    valores = [_to_float(imp) for _, imp in reversed(items)]

    fig, ax = plt.subplots(figsize=(9, max(3, len(nombres) * 0.45)))
    bars = ax.barh(nombres, valores, color="#5B8DB8", edgecolor="white")
    ax.set_xlabel("Importancia SHAP (valor absoluto medio)")
    ax.set_title(f"Top {len(nombres)} variables - Importancia SHAP")
    ax.set_xlim(0, max(valores) * 1.18 or 1)
    for bar, val in zip(bars, valores, strict=True):
        ax.text(val + max(valores) * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=7)
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def _agregar_imagen(pdf: _PDF, img_bytes: bytes) -> None:
    """Agrega una imagen PNG/JPG desde bytes al PDF usando archivo temporal."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
        tmp.write(img_bytes)
        tmp_path = tmp.name
    try:
        pdf.set_x(pdf.l_margin)
        pdf.image(tmp_path, w=170)
    finally:
        os.unlink(tmp_path)
