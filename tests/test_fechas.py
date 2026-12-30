"""Fechas: se guardan en UTC y se muestran rotuladas."""
import pytest

from src.config.fechas import ahora_utc, legible
from src.modelos import tablas


@pytest.mark.parametrize("guardada, mostrada", [
    ("2026-01-31T18:05:09+00:00", "31/01/2026 18:05 UTC"),
    ("2026-01-31T15:05:09-03:00", "31/01/2026 18:05 UTC"),
    ("2026-01-31 18:05:09", "2026-01-31 18:05:09"),  # anterior, en hora local
    ("sin fecha", "sin fecha"),
    (None, None),
])
def test_solo_se_rotula_como_utc_lo_que_tiene_zona(guardada, mostrada):
    assert legible(guardada) == mostrada


def test_lo_que_se_guarda_ahora_se_muestra_en_utc():
    assert legible(ahora_utc()).endswith(" UTC")


def test_las_tablas_de_entrenamientos_anteriores_muestran_la_fecha_rotulada():
    historial = tablas.tabla_historial([{"id": 1, "timestamp": "2026-01-31T18:05:09+00:00"}])
    previos = tablas.tabla_benchmarkings([{
        "id": 1, "tipo_problema": "regresion", "variable_objetivo": "y", "modelos_exitosos": 1,
        "modelos_fallidos": 0, "mejor_modelo": "Ridge", "fecha": "2026-01-31T18:05:09+00:00",
    }])

    assert list(historial["Fecha"]) == list(previos["Fecha"]) == ["31/01/2026 18:05 UTC"]
