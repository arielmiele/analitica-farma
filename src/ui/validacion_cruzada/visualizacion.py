"""
Dibuja un análisis ya calculado. No audita: se redibuja con cada interacción y el análisis ya se
auditó cuando se calculó.
"""
import streamlit as st

from src.config.fechas import legible
from src.modelos import criterios, diagnostico_ajuste, graficos_validacion
from src.ui import pestanas
from src.ui.graficos import mostrar_figura

_VEREDICTOS = {
    "sobreajuste_alto": (
        st.warning, "Sobreajuste alto",
        "Le va mucho mejor con los datos que vio que con los demás: con datos nuevos va a rendir menos que al entrenar.",
    ),
    "sobreajuste_moderado": (
        st.warning, "Sobreajuste moderado",
        "Le va algo mejor con los datos que vio que con los demás: con datos nuevos puede rendir menos que al entrenar.",
    ),
    "subajuste": (
        st.warning, "Posible subajuste",
        "El puntaje es bajo y casi no cambia con los datos que vio: el modelo puede ser demasiado simple o pueden faltar variables.",
    ),
    "equilibrado": (
        st.success, "Modelo equilibrado",
        "Le va casi igual con los datos que vio que con los demás, y el puntaje es bueno.",
    ),
}


def mostrar_resultados_analisis(analisis: dict) -> None:
    cv = analisis["cv_results_completos"]
    metrica = criterios.etiqueta(cv["scoring_metric"])
    datos = analisis["datos_disponibles"]
    st.subheader(f":material/troubleshoot: Resultados de {analisis['modelo']}")
    st.caption(f"{cv['cv_folds']} folds con los datos de {datos['origen']} ({datos['filas']} filas) · {legible(analisis['timestamp'])}")
    pestanas.mostrar(
        {
            "Diagnóstico": lambda: _diagnostico(analisis, metrica),
            "Curvas de aprendizaje": lambda: _curvas(analisis, metrica),
            "Puntaje por partición": lambda: _particiones(cv, metrica, analisis["modelo"]),
        },
        clave="pestana_validacion",
    )


def _diagnostico(analisis: dict, metrica: str) -> None:
    diagnostico = analisis["diagnostico"]
    avisar, titulo, explicacion = _VEREDICTOS[diagnostico["veredicto"]]
    if diagnostico["puntaje_bajo"] and diagnostico["veredicto"] != "subajuste":
        explicacion += " Además, su puntaje es bajo."
    avisar(f"**{titulo}.** {explicacion}")
    col1, col2 = st.columns(2)
    col1.metric(f"{metrica} en validación (media ± desviación)", _con_desviacion(diagnostico["puntaje"], diagnostico["desviacion"]))
    col2.metric("Brecha entre entrenamiento y validación", f"{diagnostico['brecha']:.4f}")
    minimo = diagnostico_ajuste.PUNTAJE_MINIMO[analisis["tipo_problema"]]
    st.caption(
        f"Se considera sobreajuste una brecha mayor que {diagnostico_ajuste.BRECHA_MODERADA:.2f} (alto, más de "
        f"{diagnostico_ajuste.BRECHA_ALTA:.2f}) y puntaje bajo, uno menor que {minimo:.2f}. Son valores orientativos."
    )
    st.markdown("**Qué conviene hacer**\n\n" + "\n".join(f"- {r}" for r in analisis["recomendaciones"]))


def _curvas(analisis: dict, metrica: str) -> None:
    nombre = analisis["modelo"]
    mostrar_figura(
        graficos_validacion.grafico_curvas(analisis["learning_curves"], metrica),
        archivo=f"curvas_aprendizaje_{nombre}",
        alt=f"{metrica} de {nombre} en entrenamiento y validación, y la brecha entre los dos, al sumar filas",
    )
    st.caption(
        "Las bandas son una desviación. Con pocas filas la brecha suele ser grande: para el diagnóstico cuenta "
        "la última, con todas las filas."
    )


def _particiones(cv: dict, metrica: str, nombre: str) -> None:
    for columna, (etiqueta, valor) in zip(st.columns([2, 1, 1]), [
        ("Media ± desviación", _con_desviacion(cv["mean_score"], cv["std_score"])),
        ("Mínimo", f"{cv['min_score']:.4f}"),
        ("Máximo", f"{cv['max_score']:.4f}"),
    ], strict=True):
        columna.metric(etiqueta, valor)
    mostrar_figura(
        graficos_validacion.grafico_particiones(cv["cv_scores"], metrica),
        archivo=f"particiones_{nombre}",
        alt=f"{metrica} de {nombre} en cada partición de la validación cruzada",
    )
    st.caption(
        "Puede diferir del puntaje del entrenamiento: acá las particiones se mezclan y son las "
        "elegidas arriba. El que ordena el ranking es el del entrenamiento."
    )


def _con_desviacion(media: float, desviacion: float) -> str:
    return f"{media:.4f} ± {desviacion:.4f}"
