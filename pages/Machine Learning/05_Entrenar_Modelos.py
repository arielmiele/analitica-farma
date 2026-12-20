"""
Página para entrenar y comparar varios modelos de machine learning.
"""

from src.state.estado import estado
from src.ui import entrenamiento as vistas
from src.ui.flujo import abrir_paso, cerrar_paso


def main():
    abrir_paso("entrenar")
    vistas.estadisticas()
    df = estado.df
    vistas.ayuda()
    objetivo, tipo_problema = vistas.configuracion(df)
    test_size, metrica_cv = vistas.opciones_avanzadas()
    vistas.aviso_predictoras_cambiadas()
    vistas.boton_iniciar(df, objetivo, tipo_problema, test_size, metrica_cv)

    plan = estado.datos_pre_entrenamiento
    if estado.paso_entrenamiento == "configurar_fechas" and plan:
        vistas.configurar_fechas(df, plan)
    elif estado.paso_entrenamiento == "ejecutar_entrenamiento" and plan:
        vistas.ejecutar(df, plan)
    else:
        vistas.resultados_anteriores()
    cerrar_paso("entrenar")


if __name__ == "__main__":
    main()
