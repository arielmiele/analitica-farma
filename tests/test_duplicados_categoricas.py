"""
Agrupar por columnas convertidas a categoría no debe inventar combinaciones.

Sin observed=True, pandas arma todas las combinaciones posibles y con datos reales
agota la memoria. El resultado filtrado no lo delata, así que los tests convierten
en error el aviso que pandas emite al agrupar sin indicarlo.
"""
import pandas as pd
import pytest

from src.datos.analizador import analizar_duplicados
from src.datos.limpiador import detectar_duplicados, fusionar_duplicados

pytestmark = pytest.mark.filterwarnings("error::FutureWarning")


@pytest.fixture
def con_categorica():
    """Dos categorías por dos pesos, con una sola fila repetida."""
    df = pd.DataFrame(
        {"linea": ["norte", "sur", "norte"], "peso": [1.0, 2.0, 1.0], "nota": ["a", "b", "c"]}
    )
    return df.astype({"linea": "category"})


@pytest.mark.parametrize(
    "detectar",
    [
        lambda df, ids: detectar_duplicados(df, columnas=["linea", "peso"], **ids),
        lambda df, ids: analizar_duplicados(df, columnas=["linea", "peso"]),
    ],
    ids=["limpiador", "analizador"],
)
def test_grupos_de_duplicados_con_categoricas(con_categorica, ids, detectar):
    info = detectar(con_categorica, ids)

    assert "error" not in info
    assert info["grupos_duplicados"]["conteo"].tolist() == [2]


def test_fusionar_con_categoricas_no_inventa_filas(con_categorica, ids):
    fusionado, info = fusionar_duplicados(con_categorica, columnas=["linea", "peso"], **ids)

    assert "error" not in info
    assert len(fusionado) == 2
