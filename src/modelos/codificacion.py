"""
Cómo se convirtió cada predictora en números al entrenar, y cómo repetirlo sobre un archivo nuevo.

`preprocesamiento` deduce el tipo, el formato de fecha y las categorías de los datos que recibe. Con un
archivo nuevo eso falla sin aviso: si solo trae la línea L3, L3 pasa a ser la categoría de referencia y
se predice como si fuera L1. Por eso lo deducido al entrenar se guarda con el entrenamiento y acá solo
se aplica: el archivo nuevo se lee como texto y no decide nada.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from src.datos.fechas import es_ambigua, leer_con_formato, leer_fechas, mejor_formato
from src.errores import ErrorDeOperacion
from src.modelos.preprocesamiento import OTROS, categorias_principales

NUMERO, FECHA, CATEGORIA, SI_NO = "numero", "fecha", "categoria", "si_no"

# Como nombra get_dummies la columna de los vacíos
_VACIO = "nan"
_COMPONENTES = {"año": "year", "mes": "month", "dia": "day"}
_BOOLEANOS = {"true": "True", "false": "False"}
_PARTES_DE_FECHA = {"%Y": "AAAA", "%y": "AA", "%m": "MM", "%d": "DD", "%H": "HH", "%M": "MM", "%S": "SS", "%f": "ffffff"}


# ── Al entrenar ──────────────────────────────────────────────────────────────

def aprender(X: pd.DataFrame, sin_usar: Sequence[str] = ()) -> List[Dict]:
    """
    Args:
        X (pd.DataFrame): las predictoras elegidas, antes de tratar las fechas
        sin_usar (list): las que el entrenamiento descarta (fechas que se eligió eliminar)

    Returns:
        list: por cada predictora, {'columna', 'tipo'} y lo propio del tipo. Solo textos, para que
        pasar por JSON no cambie nada
    """
    return [
        {"columna": columna, **descripcion}
        for columna in X.columns
        if columna not in sin_usar and (descripcion := _describir(X[columna]))
    ]


def _describir(serie: pd.Series) -> Dict | None:
    """Mismo orden que `preparar_datos_para_ml`: fecha, categoría, sí/no y número. None si no se usa."""
    lectura = leer_fechas(serie)
    if lectura is not None:
        return {"tipo": FECHA, "formato": lectura[1]}
    if serie.dtype == object or isinstance(serie.dtype, pd.CategoricalDtype):
        return _describir_categoria(serie)
    if pd.api.types.is_bool_dtype(serie):
        return {"tipo": SI_NO}
    if pd.api.types.is_numeric_dtype(serie):
        return {"tipo": NUMERO}
    return None


def _describir_categoria(serie: pd.Series) -> Dict:
    valores = serie.dropna()
    principales = categorias_principales(serie)
    hay_vacios = len(valores) < len(serie)
    # Al agrupar, los vacíos de una columna de texto van a «OTROS»; los de una categórica quedan aparte
    agrupa_vacios = principales is not None and serie.dtype == object
    return {
        "tipo": CATEGORIA,
        "lectura": _como_se_lee(valores),
        "conocidas": sorted({str(v) for v in valores.unique()}),
        "principales": None if principales is None else [str(v) for v in principales],
        "vacios": (OTROS if agrupa_vacios else _VACIO) if hay_vacios else None,
    }


def _como_se_lee(valores: pd.Series) -> str:
    """Un código 1 pasado a categoría tiene que reconocerse en un archivo que diga 1, 01 o 1.0."""
    tipos = {type(v) for v in valores.unique()}
    if tipos and all(issubclass(t, (bool, np.bool_)) for t in tipos):
        return SI_NO
    if tipos and all(issubclass(t, (int, float, np.number)) and t is not bool for t in tipos):
        return NUMERO
    return "texto"


# ── Al predecir ──────────────────────────────────────────────────────────────

@dataclass
class Codificado:
    matriz: np.ndarray  # una fila por fila del archivo, con las columnas en el orden del entrenamiento
    impedimentos: np.ndarray  # por qué no se puede predecir cada fila; '' si se puede
    notas: np.ndarray  # qué tener en cuenta de una fila que sí se puede predecir; '' si nada
    avisos: List[str] = field(default_factory=list)  # sobre el archivo entero


def necesarias(codificacion: List[Dict], columnas_entrenamiento: Sequence[str]) -> List[Dict]:
    """Las predictoras que llegaron al modelo: una columna sin valores al entrenar no se exige."""
    finales = set(columnas_entrenamiento)
    return [c for c in codificacion if finales & set(_columnas_que_produce(c))]


def _columnas_que_produce(descripcion: Dict) -> List[str]:
    nombre = descripcion["columna"]
    if descripcion["tipo"] == FECHA:
        return [f"{nombre}_{componente}" for componente in _COMPONENTES]
    if descripcion["tipo"] == CATEGORIA:
        niveles = descripcion["principales"] or descripcion["conocidas"]
        return [f"{nombre}_{nivel}" for nivel in (*niveles, OTROS, _VACIO)]
    return [nombre]


# Con decenas de categorías la tabla de columnas no se lee
_CATEGORIAS_A_LA_VISTA = 5


def que_se_espera(descripcion: Dict) -> str:
    """El contenido de la columna, para mostrar."""
    tipo = descripcion["tipo"]
    if tipo == FECHA:
        return f"Fecha {formato_legible(descripcion['formato'])}" if descripcion["formato"] else "Fecha"
    if tipo == SI_NO:
        return "True o False"
    if tipo == NUMERO:
        return "Número"
    conocidas = descripcion["principales"] or descripcion["conocidas"]
    texto = f"Categoría: {', '.join(conocidas[:_CATEGORIAS_A_LA_VISTA])}"
    if len(conocidas) > _CATEGORIAS_A_LA_VISTA:
        texto += f" y {len(conocidas) - _CATEGORIAS_A_LA_VISTA} más"
    return texto + (" u otra poco frecuente" if descripcion["principales"] else "")


def formato_legible(formato: str) -> str:
    """'%d/%m/%Y' -> 'DD/MM/AAAA'."""
    for parte, texto in _PARTES_DE_FECHA.items():
        formato = formato.replace(parte, texto)
    return formato.replace("%b", "mes abreviado").replace("%B", "mes")


def aplicar(
    codificacion: List[Dict], columnas_entrenamiento: Sequence[str], X_train, datos: pd.DataFrame
) -> Codificado:
    """
    Args:
        columnas_entrenamiento (list): las que recibe el modelo, en su orden
        X_train: con qué valores entrenó el modelo; de ahí sale el rango de cada variable
        datos (pd.DataFrame): el archivo nuevo leído como texto, con todas las columnas necesarias
    """
    if len(set(columnas_entrenamiento)) < len(columnas_entrenamiento):
        # Una categoría de una columna y otra columna pueden terminar con el mismo nombre
        raise ErrorDeOperacion(
            "Dos variables del modelo tienen el mismo nombre después de codificarlas y no se pueden "
            "distinguir. Cambiar el nombre de una columna y volver a entrenar."
        )
    filas = len(datos)
    resultado = Codificado(
        matriz=np.zeros((filas, len(columnas_entrenamiento))),
        impedimentos=np.full(filas, "", dtype=object),
        notas=np.full(filas, "", dtype=object),
    )
    destino = _Destino(resultado, {c: i for i, c in enumerate(columnas_entrenamiento)}, _rangos(X_train))
    for descripcion in necesarias(codificacion, columnas_entrenamiento):
        _APLICAR[descripcion["tipo"]](destino, descripcion, datos[descripcion["columna"]].reset_index(drop=True))
        destino.escritas.update(_columnas_que_produce(descripcion))
    sin_origen = [c for c in columnas_entrenamiento if c not in destino.escritas]
    if sin_origen:
        raise ErrorDeOperacion(f"No se sabe cómo calcular {', '.join(sin_origen)}. Volver a entrenar.")
    return resultado


def _rangos(X_train) -> np.ndarray:
    """Mínimo y máximo de cada columna; en Supabase un faltante vuelve como None."""
    valores = pd.DataFrame(np.asarray(X_train, dtype=float))
    return np.array([valores.min(), valores.max()])


class _Destino:
    """Dónde escribe cada columna del archivo: su lugar en la matriz y las observaciones de cada fila."""

    def __init__(self, resultado: Codificado, posiciones: Dict[str, int], rangos: np.ndarray):
        self.resultado, self.posiciones, self.rangos = resultado, posiciones, rangos
        self.escritas: set = set()

    def escribir(self, columna: str, valores) -> None:
        """Sin lugar en la matriz no hace nada: es la categoría de referencia, que son todos ceros."""
        if columna in self.posiciones:
            self.resultado.matriz[:, self.posiciones[columna]] = valores

    def impedir(self, filas, textos) -> None:
        _agregar(self.resultado.impedimentos, filas, textos)

    def anotar(self, filas, textos) -> None:
        _agregar(self.resultado.notas, filas, textos)

    def anotar_fuera_de_rango(self, columna: str, valores: pd.Series) -> None:
        if columna not in self.posiciones:
            return
        minimo, maximo = self.rangos[:, self.posiciones[columna]]
        # isclose: el mismo número leído de dos formas puede diferir en el último decimal
        fuera = ((valores < minimo) & ~np.isclose(valores, minimo)) | ((valores > maximo) & ~np.isclose(valores, maximo))
        self.anotar(fuera, [
            f"{columna}: {v:g} está fuera del rango de entrenamiento ({minimo:g} a {maximo:g})" for v in valores[fuera]
        ])


def _agregar(observaciones: np.ndarray, filas, textos) -> None:
    posiciones = np.flatnonzero(np.asarray(filas, dtype=bool))
    textos = [textos] * len(posiciones) if isinstance(textos, str) else textos
    for posicion, texto in zip(posiciones, textos, strict=True):
        previo = observaciones[posicion]
        observaciones[posicion] = f"{previo}; {texto}" if previo else texto


def _aplicar_numero(destino: _Destino, descripcion: Dict, textos: pd.Series) -> None:
    columna = descripcion["columna"]
    valores = pd.to_numeric(textos, errors="coerce").astype(float)
    ilegibles = valores.isna() & textos.notna()
    destino.impedir(ilegibles, [f"{columna}: «{t}» no es un número" for t in textos[ilegibles]])
    # Un infinito cuenta como faltante, igual que al entrenar
    valores = valores.replace([np.inf, -np.inf], np.nan)
    destino.anotar(valores.isna() & ~ilegibles, f"{columna}: sin valor, se usó la media del entrenamiento")
    destino.anotar_fuera_de_rango(columna, valores)
    destino.escribir(columna, valores)


def _aplicar_fecha(destino: _Destino, descripcion: Dict, textos: pd.Series) -> None:
    columna, formato = descripcion["columna"], descripcion["formato"]
    if formato is None:
        # Se convirtió a fecha en «Validar datos» y no quedó el formato: se deduce, y si es dudoso se dice
        formato = mejor_formato(textos)
        if es_ambigua(textos, formato):
            destino.resultado.avisos.append(
                f"Las fechas de «{columna}» se leyeron como {formato_legible(formato)}, aunque también podrían ser "
                "mes/día. Si no es así, usar el formato AAAA-MM-DD."
            )
    fechas = leer_con_formato(textos, formato) if formato else pd.Series(pd.NaT, index=textos.index)
    ilegibles = fechas.isna() & textos.notna()
    esperado = f" con formato {formato_legible(formato)}" if formato else ""
    destino.impedir(ilegibles, [f"{columna}: «{t}» no es una fecha{esperado}" for t in textos[ilegibles]])
    destino.anotar(textos.isna(), f"{columna}: sin valor, se usó la media del entrenamiento")
    for componente, atributo in _COMPONENTES.items():
        valores = getattr(fechas.dt, atributo).astype(float)
        destino.anotar_fuera_de_rango(f"{columna}_{componente}", valores)
        destino.escribir(f"{columna}_{componente}", valores)


def _aplicar_si_no(destino: _Destino, descripcion: Dict, textos: pd.Series) -> None:
    columna = descripcion["columna"]
    valores = textos.str.strip().str.lower().map({"true": 1.0, "false": 0.0})
    vacios = textos.isna()
    ilegibles = valores.isna() & ~vacios
    destino.impedir(ilegibles, [f"{columna}: «{t}» no es True ni False" for t in textos[ilegibles]])
    destino.impedir(vacios, f"{columna}: sin valor, y al entrenar no había vacíos")
    destino.escribir(columna, valores)


def _aplicar_categoria(destino: _Destino, descripcion: Dict, textos: pd.Series) -> None:
    columna, principales = descripcion["columna"], descripcion["principales"]
    categorias = _reconocer(textos, descripcion)
    vacios = textos.isna()
    nuevas = ~vacios & ~categorias.isin(descripcion["conocidas"])
    if descripcion["vacios"] is None:
        destino.impedir(vacios, f"{columna}: sin valor, y al entrenar no había vacíos")
    if principales is None:
        destino.impedir(nuevas, [f"{columna}: «{t}» no estaba al entrenar" for t in textos[nuevas]])
    else:
        destino.anotar(nuevas, [f"{columna}: «{t}» no estaba al entrenar, se agrupó en «{OTROS}»" for t in textos[nuevas]])
        categorias = categorias.where(categorias.isin(principales), OTROS)
    categorias = categorias.mask(vacios, descripcion["vacios"])
    for nivel in categorias.dropna().unique():
        destino.escribir(f"{columna}_{nivel}", (categorias == nivel).astype(float))


def _reconocer(textos: pd.Series, descripcion: Dict) -> pd.Series:
    """Cada valor con el nombre que tenía al entrenar; el que no se reconoce queda como está."""
    if descripcion["lectura"] == SI_NO:
        nombres = textos.str.strip().str.lower().map(_BOOLEANOS)
    elif descripcion["lectura"] == NUMERO:
        nombres = pd.to_numeric(textos, errors="coerce").map({float(c): c for c in descripcion["conocidas"]})
    else:
        return textos
    return nombres.where(nombres.notna(), textos)


_APLICAR = {NUMERO: _aplicar_numero, FECHA: _aplicar_fecha, SI_NO: _aplicar_si_no, CATEGORIA: _aplicar_categoria}
