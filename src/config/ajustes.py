"""
Configuración que necesitan las capas de abajo. No depende de Streamlit.

app.py la carga al arrancar desde st.secrets (ver src/state/secretos.py). Lo que no se
configure sale de las variables de entorno, así que los scripts y tests no necesitan la app.
"""
import os

# Semilla única de particiones, modelos y muestreos: un mismo dataset da los mismos resultados
SEMILLA = 42

_configurado: dict[str, str] = {}


def configurar(
    backend: str = "", supabase_url: str = "", supabase_key: str = "", clave_modelos: str = ""
) -> None:
    """Fija los valores que tienen prioridad sobre el entorno. Un valor vacío no pisa nada."""
    _configurado.clear()
    _configurado.update(
        backend=backend, supabase_url=supabase_url, supabase_key=supabase_key, clave_modelos=clave_modelos
    )


def backend() -> str:
    """'sqlite' (por defecto) o 'supabase'."""
    return (_configurado.get("backend") or os.getenv("DB_BACKEND", "sqlite")).lower()


def clave_modelos() -> str:
    """Secreto con el que se firman los modelos guardados; cadena vacía si no está configurado."""
    return _configurado.get("clave_modelos") or os.getenv("AUTH_MODEL_KEY", "")


def supabase_credenciales() -> tuple[str, str]:
    """URL y clave del proyecto; cadenas vacías si no están configuradas."""
    url = _configurado.get("supabase_url") or os.getenv("SUPABASE_URL", "")
    clave = _configurado.get("supabase_key") or os.getenv("SUPABASE_KEY", "")
    return url, clave
