"""
Configuración que necesitan las capas de abajo. No depende de Streamlit.

app.py la carga al arrancar desde st.secrets (ver src/state/secretos.py). Lo que no se
configure sale de las variables de entorno, así que los scripts y tests no necesitan la app.
"""
import os

# Semilla única de particiones, modelos y muestreos: un mismo dataset da los mismos resultados
SEMILLA = 42

_configurado: dict[str, str] = {}


def configurar(backend: str = "", supabase_url: str = "", supabase_key: str = "") -> None:
    """Fija los valores que tienen prioridad sobre el entorno. Un valor vacío no pisa nada."""
    _configurado.clear()
    _configurado.update(backend=backend, supabase_url=supabase_url, supabase_key=supabase_key)


def backend() -> str:
    """'sqlite' (por defecto) o 'supabase'."""
    return (_configurado.get("backend") or os.getenv("DB_BACKEND", "sqlite")).lower()


def supabase_credenciales() -> tuple[str, str]:
    """URL y clave del proyecto; cadenas vacías si no están configuradas."""
    url = _configurado.get("supabase_url") or os.getenv("SUPABASE_URL", "")
    clave = _configurado.get("supabase_key") or os.getenv("SUPABASE_KEY", "")
    return url, clave
