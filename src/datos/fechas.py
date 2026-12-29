"""
La única lectura de fechas de la aplicación: la usan la validación, la corrección de tipos
y la preparación de datos para entrenar, para que un texto se lea siempre igual.

Una columna de texto es de fechas si un mismo formato lee todos sus valores.
"""
import pandas as pd

# Día/mes antes que mes/día porque es la convención local; gana el primero que lee todos los valores
FORMATOS_FECHA = (
    '%Y-%m-%d', '%Y/%m/%d', '%Y.%m.%d',
    '%Y-%m-%d %H:%M:%S', '%Y-%m-%d %H:%M', '%Y-%m-%d %H:%M:%S.%f',
    '%Y-%m-%dT%H:%M:%S', '%Y-%m-%dT%H:%M', '%Y-%m-%dT%H:%M:%S.%f', '%Y-%m-%dT%H:%M:%SZ',
    '%d/%m/%Y', '%d-%m-%Y', '%d.%m.%Y', '%d/%m/%Y %H:%M:%S', '%d/%m/%Y %H:%M', '%d/%m/%y', '%d-%m-%y',
    '%m/%d/%Y', '%m-%d-%Y', '%m/%d/%Y %H:%M:%S', '%m/%d/%Y %H:%M', '%m/%d/%y',
    '%d %b %Y', '%d %B %Y', '%b %d %Y', '%B %d %Y',
)

# Desde qué proporción de valores legibles se avisa que una columna «casi» es de fechas
PROPORCION_CASI_FECHA = 0.8

# Valores con los que se descartan formatos antes de recorrer toda la columna
_FILAS_DE_PRUEBA = 100


def _es_texto(serie: pd.Series) -> bool:
    return serie.dtype == object or isinstance(serie.dtype, pd.StringDtype)


def leer_con_formato(serie: pd.Series, formato: str) -> pd.Series:
    """Deja vacío lo que no tenga ese formato: quien llama decide qué hacer con eso."""
    limpia = serie.map(lambda v: v.strip() if isinstance(v, str) else v)
    return pd.to_datetime(limpia, format=formato, errors='coerce')


def _mejor_lectura(serie: pd.Series):
    """
    El formato que lee más valores, o el primero que los lee todos.

    Returns:
        tuple: (formato, fechas, cuántos valores no vacíos lee) o None si ninguno lee la mitad
    """
    if not _es_texto(serie):
        return None
    valores = serie.dropna()
    if valores.empty:
        return None
    prueba = valores.iloc[:_FILAS_DE_PRUEBA]
    mejor = None
    for formato in FORMATOS_FECHA:
        if leer_con_formato(prueba, formato).notna().sum() < len(prueba) / 2:
            continue
        fechas = leer_con_formato(serie, formato)
        leidos = int(fechas.notna().sum())
        if mejor is None or leidos > mejor[2]:
            mejor = (formato, fechas, leidos)
        if leidos == len(valores):
            break
    return mejor


def mejor_formato(serie: pd.Series) -> str | None:
    """El que lee más valores, aunque no sean todos; None si ninguno lee la mitad."""
    lectura = _mejor_lectura(serie)
    return lectura[0] if lectura else None


def leer_fechas(serie: pd.Series):
    """
    Convierte la columna a fechas sin dejar vacío ningún valor que no lo estuviera.

    Returns:
        tuple: (fechas, formato), con formato None si ya eran fechas; None si no es de fechas
    """
    if pd.api.types.is_datetime64_any_dtype(serie):
        return serie, None
    lectura = _mejor_lectura(serie)
    if lectura is None or lectura[2] < serie.notna().sum():
        return None
    return lectura[1], lectura[0]


def es_columna_fecha(serie: pd.Series) -> bool:
    """Los números nunca son fechas: habría que adivinar qué representan."""
    return leer_fechas(serie) is not None


def es_ambigua(serie: pd.Series, formato: str | None) -> bool:
    """True si leer día/mes como mes/día también sirve para todos los valores y da otra cosa."""
    if not formato or not formato.startswith('%d') or '%m' not in formato:
        return False
    invertido = formato.replace('%d', '%_').replace('%m', '%d').replace('%_', '%m')
    como_esta, al_reves = leer_con_formato(serie, formato), leer_con_formato(serie, invertido)
    return al_reves.notna().sum() == serie.notna().sum() and not al_reves.equals(como_esta)


def casi_fecha(serie: pd.Series) -> dict | None:
    """
    Para columnas en las que la mayoría son fechas, pero no todos los valores.

    Returns:
        dict: {'no_leidos', 'total', 'ejemplos'} o None
    """
    lectura = _mejor_lectura(serie)
    if lectura is None:
        return None
    _, fechas, leidos = lectura
    total = int(serie.notna().sum())
    if not PROPORCION_CASI_FECHA * total <= leidos < total:
        return None
    sin_leer = serie[fechas.isna() & serie.notna()]
    return {
        'no_leidos': total - leidos,
        'total': total,
        'ejemplos': [str(v) for v in sin_leer.unique()[:5]],
    }
