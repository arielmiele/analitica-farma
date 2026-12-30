"""
Si un modelo está sobreajustado o subajustado y qué conviene hacer, según su validación cruzada
y su curva de aprendizaje. Funciones puras: audita quien las llama.
"""
from typing import Dict, List

from src.modelos import criterios

# Brecha: cuánto mejor es el puntaje con los datos que el modelo vio que con los que no vio
BRECHA_MODERADA = 0.10
BRECHA_ALTA = 0.15
PUNTAJE_MINIMO = {"clasificacion": 0.7, "regresion": 0.5}
DESVIACION_ALTA = 0.10
# Cuánto tiene que subir la validación en el último tercio de la curva para decir que todavía mejora
SUBIDA_MINIMA = 0.02


def diagnosticar(cv: Dict, curvas: Dict, tipo_problema: str) -> Dict:
    """
    Un solo veredicto por modelo. Cuenta la brecha con todos los datos y no la máxima de la curva,
    que casi siempre es la de entrenar con pocas filas.

    Returns:
        dict: veredicto ('sobreajuste_alto', 'sobreajuste_moderado', 'subajuste' o 'equilibrado'),
            brecha, puntaje, desviacion y puntaje_bajo
    """
    brecha, puntaje = curvas["final_gap"], cv["mean_score"]
    puntaje_bajo = puntaje < PUNTAJE_MINIMO["clasificacion" if tipo_problema == "clasificacion" else "regresion"]
    # Con brecha y puntaje bajo a la vez manda la brecha: un modelo más complejo la agrandaría
    if brecha > BRECHA_ALTA:
        veredicto = "sobreajuste_alto"
    elif brecha > BRECHA_MODERADA:
        veredicto = "sobreajuste_moderado"
    elif puntaje_bajo:
        veredicto = "subajuste"
    else:
        veredicto = "equilibrado"
    return {
        "veredicto": veredicto, "brecha": brecha, "puntaje": puntaje,
        "desviacion": cv["std_score"], "puntaje_bajo": puntaje_bajo,
    }


def recomendar(diagnostico: Dict, cv: Dict, curvas: Dict, modelo: Dict, resultados: Dict) -> List[str]:
    """De una a cuatro frases, con los números del análisis y algo que se pueda hacer en la app."""
    veredicto = diagnostico["veredicto"]
    if veredicto == "equilibrado":
        frases = ["No hace falta corregir nada: se puede tener en cuenta en «Recomendar modelo»."]
    elif veredicto == "subajuste":
        frases = [_por_subajuste(modelo, resultados)]
    else:
        frases = _por_sobreajuste(modelo, resultados)
    frases += _por_la_curva(curvas, veredicto)
    if diagnostico["desviacion"] > DESVIACION_ALTA:
        frases.append(
            f"El puntaje cambia mucho según la partición (de {cv['min_score']:.2f} a {cv['max_score']:.2f}): "
            "revisar en «Analizar calidad» si hay valores atípicos o clases con pocos casos."
        )
    return frases


def _por_sobreajuste(modelo: Dict, resultados: Dict) -> List[str]:
    frases = []
    parecidos = _con_puntaje_parecido_o_mejor(modelo, resultados)
    if parecidos:
        frases.append(
            f"Con un puntaje parecido o mejor al entrenar: {_enumerar(parecidos)}. Analizar acá su brecha y, "
            "si es menor, preferir ese modelo en «Recomendar modelo»."
        )
    predictoras = resultados.get("predictoras_seleccionadas") or []
    if len(predictoras) > 1:
        frases.append(
            f"Se usan {len(predictoras)} predictoras: quitar en «Configurar datos» las que no tengan relación "
            "con el proceso le deja menos detalles para memorizar."
        )
    return frases


def _por_subajuste(modelo: Dict, resultados: Dict) -> str:
    mejores = _con_puntaje_parecido_o_mejor(modelo, resultados, margen=0)
    if mejores:
        return f"Con mejor puntaje al entrenar: {_enumerar(mejores)}. Conviene empezar por ahí antes que por este modelo."
    return ("Ningún otro modelo entrenado lo supera, así que el límite parece estar en los datos: revisar en "
            "«Configurar datos» si quedó afuera alguna variable que influya en el resultado.")


def _por_la_curva(curvas: Dict, veredicto: str) -> List[str]:
    """Si sumar filas ayudaría, comparando el final de la curva con dos tercios de los datos."""
    filas, validacion = curvas["train_sizes"], curvas["validation_scores_mean"]
    anteriores = [i for i, n in enumerate(filas) if n <= filas[-1] * 2 / 3]
    if not anteriores:
        return []
    desde = anteriores[-1]
    tramo = f"{validacion[desde]:.2f} con {filas[desde]} filas, {validacion[-1]:.2f} con {filas[-1]}"
    if validacion[-1] - validacion[desde] > SUBIDA_MINIMA:
        return [f"La validación todavía mejora al sumar filas ({tramo}): cargar más datos puede ayudar."]
    if veredicto == "equilibrado":
        return []
    return [f"La validación ya no mejora al sumar filas ({tramo}): más datos del mismo tipo no alcanzarían."]


def _con_puntaje_parecido_o_mejor(modelo: Dict, resultados: Dict, margen: float | None = None) -> List[str]:
    """
    Hasta dos modelos del mismo entrenamiento, del mejor al peor. Se comparan los puntajes del
    entrenamiento, que usan las mismas particiones para todos.

    Args:
        margen: cuánto por debajo se acepta; si no se indica, la desviación del modelo
    """
    metrica = criterios.metrica_del_entrenamiento(resultados)
    propio = criterios.puntaje(modelo, metrica, resultados)
    if propio is None:
        return []
    minimo = propio[0] - (propio[1] if margen is None else margen)
    parecidos = []
    for otro in criterios.ordenar(resultados.get("modelos_exitosos", []), metrica, resultados):
        puntaje = criterios.puntaje(otro, metrica, resultados)
        if otro["nombre"] == modelo["nombre"] or puntaje is None:
            continue
        if puntaje[0] > minimo:
            parecidos.append((otro["nombre"], puntaje[0]))
    return [f"{nombre} ({valor:.2f})" for nombre, valor in parecidos[:2]]


def _enumerar(nombres: List[str]) -> str:
    return " y ".join(nombres)
