"""
La tabla comparativa de la página 08 se ordena con cualquiera de los criterios que ofrece.
"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

PAGINA = str(Path(__file__).parent.parent / "pages" / "Machine Learning" / "08_Recomendar_Modelo.py")

CRITERIOS = {
    "clasificacion": ["accuracy", "f1", "precision", "recall"],
    "regresion": ["r2", "rmse", "mae", "mse"],
}


@pytest.mark.parametrize("tipo, criterio", [(t, c) for t, criterios in CRITERIOS.items() for c in criterios])
def test_recomienda_con_cada_criterio(tipo, criterio):
    # En cada métrica "B" es mejor: más alta, o más baja si es un error
    errores = ["rmse", "mae", "mse"]
    modelos = [
        {"nombre": nombre, "tiempo_entrenamiento": 0.1,
         "metricas": {m: (1 - valor if m in errores else valor) for m in CRITERIOS[tipo]}}
        for nombre, valor in (("A", 0.6), ("B", 0.9))
    ]
    pagina = AppTest.from_file(PAGINA, default_timeout=60)
    pagina.session_state["resultados_benchmarking"] = {
        "tipo_problema": tipo, "variable_objetivo": "y", "modelos_exitosos": modelos, "mejor_modelo": modelos[1],
    }

    pagina.run()
    pagina.radio[0].set_value(criterio).run()
    next(b for b in pagina.button if "Obtener recomendación" in b.label).click().run()

    assert not pagina.exception and not pagina.error
    assert pagina.dataframe[0].value["Modelo"].tolist() == ["B", "A"]
