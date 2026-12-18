"""
La barra lateral se dibuja en todas las páginas: un estado intermedio no puede romperla.
"""
import pandas as pd
from streamlit.testing.v1 import AppTest


def _barra():
    from src.ui.sidebar import SidebarComponents

    SidebarComponents.render_dataset_info()


def test_la_barra_lateral_admite_el_tipo_de_problema_sin_definir():
    pagina = AppTest.from_function(_barra, default_timeout=60)
    # Así queda la sesión al pulsar "Cambiar tipo de problema"
    for clave, valor in {"df": pd.DataFrame({"a": [1, 2]}), "filename": "lotes.csv",
                         "variable_objetivo": "a", "tipo_problema": None}.items():
        pagina.session_state[clave] = valor

    pagina.run()

    assert not pagina.exception
    assert any("Sin definir" in texto.value for texto in pagina.markdown)
