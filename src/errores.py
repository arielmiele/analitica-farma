"""
Excepción común para avisar que una operación falló. No depende de ninguna capa.
"""
from contextlib import contextmanager


class ErrorDeOperacion(RuntimeError):
    """El mensaje está escrito para mostrárselo al usuario."""


@contextmanager
def al_fallar(mensaje: str):
    """Convierte cualquier error del bloque en ErrorDeOperacion, conservando la causa."""
    try:
        yield
    except ErrorDeOperacion:
        raise
    except Exception as e:
        raise ErrorDeOperacion(f"{mensaje}: {e}") from e
