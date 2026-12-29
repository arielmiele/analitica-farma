"""
Con qué se ordenan los modelos y se elige el mejor.

Se ordena por validación cruzada de los datos de entrenamiento. Los de prueba solo informan: si
también eligieran, la métrica del ganador saldría mejor de lo que es. Los entrenamientos
anteriores a esta regla no tienen 'regla_orden': conservan su orden, por accuracy o R² de prueba.
"""
import math
from typing import Dict, List, Optional, Tuple

from sklearn.metrics import make_scorer, precision_score

# Criterios de cada tipo de problema (el primero es el de por defecto)
CRITERIOS = {
    'clasificacion': {
        'f1_macro': 'F1 macro',
        'balanced_accuracy': 'Balanced accuracy',
        'accuracy': 'Accuracy',
        'precision_macro': 'Precision macro',
    },
    'regresion': {'r2': 'R²', 'rmse': 'RMSE', 'mae': 'MAE'},
}

# Las que se pueden elegir al entrenar en clasificación. F1 macro pesa igual todas las clases:
# ignorar la minoritaria baja el puntaje
METRICAS_CV_CLASIFICACION = {
    clave: CRITERIOS['clasificacion'][clave] for clave in ('f1_macro', 'balanced_accuracy', 'accuracy')
}

MENOR_ES_MEJOR = {'rmse', 'mae', 'mse'}

# scikit-learn da los errores en negativo, para que más siempre sea mejor
_SCORERS = {
    'rmse': 'neg_root_mean_squared_error',
    'mae': 'neg_mean_absolute_error',
    'precision_macro': make_scorer(precision_score, average='macro', zero_division=0),
}

# Balanced accuracy es el promedio del recall de cada clase
_EN_PRUEBA = {'balanced_accuracy': 'recall_macro'}


def _tipo(tipo_problema: str) -> str:
    return 'clasificacion' if tipo_problema == 'clasificacion' else 'regresion'


def scorers(tipo_problema: str) -> Dict:
    return {clave: _SCORERS.get(clave, clave) for clave in CRITERIOS[_tipo(tipo_problema)]}


def puntajes_cv(resultado_cv: Dict, tipo_problema: str) -> Dict:
    """Media y desviación de cada criterio, a partir de lo que devuelve cross_validate."""
    puntajes = {}
    for clave in CRITERIOS[_tipo(tipo_problema)]:
        por_pliegue = resultado_cv[f'test_{clave}']
        media = -por_pliegue.mean() if clave in MENOR_ES_MEJOR else por_pliegue.mean()
        puntajes[clave] = {'media': float(media), 'std': float(por_pliegue.std())}
    return puntajes


def metrica_del_entrenamiento(resultados: Dict) -> str:
    if resultados.get('tipo_problema') != 'clasificacion':
        return 'r2'
    # Los primeros benchmarkings no guardaban la métrica: usaban accuracy
    return resultados.get('metrica_cv') or 'accuracy'


def etiqueta(metrica: str) -> str:
    return next((nombres[metrica] for nombres in CRITERIOS.values() if metrica in nombres), metrica)


def puntaje(modelo: Dict, metrica: str, resultados: Dict) -> Optional[Tuple[float, float]]:
    """
    Media y desviación del modelo en la validación cruzada, o None si no tiene: falló algún
    pliegue (NaN, que vuelve como None desde Supabase) o es un entrenamiento anterior, que
    solo guardaba la métrica con la que se entrenó.
    """
    if 'puntajes_cv' in modelo:
        valores = modelo['puntajes_cv'].get(metrica, {})
        media, std = valores.get('media'), valores.get('std')
    elif metrica == metrica_del_entrenamiento(resultados):
        metricas = modelo.get('metricas', {})
        media, std = metricas.get('cv_score_media'), metricas.get('cv_score_std')
    else:
        return None
    if media is None or math.isnan(media):
        return None
    return media, std


def disponibles(resultados: Dict) -> Dict:
    """Los criterios que tienen puntaje en al menos un modelo, con su nombre."""
    return {
        clave: nombre
        for clave, nombre in CRITERIOS[_tipo(resultados['tipo_problema'])].items()
        if any(puntaje(m, clave, resultados) for m in resultados['modelos_exitosos'])
    }


def ordenar(modelos: List[Dict], metrica: str, resultados: Dict) -> List[Dict]:
    """
    Del mejor al peor en validación cruzada. Los que no tienen puntaje van al final.
    Los empates siguen el orden del catálogo: es fijo, así que con los mismos datos gana el mismo.
    """
    def clave(modelo):
        valores = puntaje(modelo, metrica, resultados)
        posicion = modelo.get('posicion_catalogo', 0)
        if valores is None:
            return (True, 0.0, posicion)
        # Redondeado: dos promedios iguales pueden diferir en el último decimal según el orden de la suma
        media = round(valores[0], 10)
        return (False, media if metrica in MENOR_ES_MEJOR else -media, posicion)

    return sorted(modelos, key=clave)


def regla_de_orden(metrica: str, mejor: Optional[Dict], resultados: Dict) -> Dict:
    """Lo que se guarda con el entrenamiento para poder decir después por qué ganó el mejor modelo."""
    valores = puntaje(mejor, metrica, resultados) if mejor else None
    return {
        'metrica': metrica,
        'etiqueta': en_validacion_cruzada(metrica),
        'valor': valores[0] if valores else None,
    }


def en_validacion_cruzada(metrica: str) -> str:
    return f"{etiqueta(metrica)} (validación cruzada)"


def es_anterior(resultados: Dict) -> bool:
    """Si el entrenamiento se ordenó con la regla vieja, por los datos de prueba."""
    return 'regla_orden' not in resultados


def nombre_de_la_regla(resultados: Dict) -> str:
    """Con qué se ordenó este entrenamiento, para mostrar."""
    if es_anterior(resultados):
        return "Accuracy (prueba)" if resultados.get('tipo_problema') == 'clasificacion' else "R² (prueba)"
    return resultados['regla_orden']['etiqueta']


def valor_de_la_regla(modelo: Dict, resultados: Dict) -> Optional[float]:
    """El valor del modelo en aquello con lo que se ordenó este entrenamiento."""
    if es_anterior(resultados):
        clave = 'accuracy' if resultados.get('tipo_problema') == 'clasificacion' else 'r2'
        return modelo.get('metricas', {}).get(clave)
    valores = puntaje(modelo, resultados['regla_orden']['metrica'], resultados)
    return valores[0] if valores else None


def metrica_de_prueba(modelo: Dict, metrica: str, tipo_problema: str) -> str:
    """
    La métrica de prueba que se compara con un criterio. Los entrenamientos anteriores no tienen
    las macro: en ese caso, accuracy.
    """
    equivalente = _EN_PRUEBA.get(metrica, metrica)
    if equivalente in modelo['metricas']:
        return equivalente
    return 'accuracy' if tipo_problema == 'clasificacion' else 'r2'
