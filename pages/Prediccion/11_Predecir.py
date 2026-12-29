"""
Página para predecir con un CSV nuevo usando el modelo elegido.
"""
from src.services import prediccion
from src.state.estado import estado
from src.ui import prediccion as vistas
from src.ui.flujo import abrir_paso, cerrar_paso


def main():
    abrir_paso("predecir")
    benchmarking = estado.resultados_benchmarking
    vistas.ayuda()
    nombre = vistas.modelo(benchmarking, estado.modelo_final)
    if prediccion.se_puede_predecir(benchmarking):
        vistas.columnas_necesarias(benchmarking)
        vistas.subir(benchmarking, nombre)
        vistas.resultado()
    else:
        vistas.pedir_reentrenar()
    cerrar_paso("predecir")


if __name__ == "__main__":
    main()
