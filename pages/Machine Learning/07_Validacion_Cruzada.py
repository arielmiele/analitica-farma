"""
Página de validación cruzada: si un modelo está sobreajustado o subajustado y qué conviene hacer.
"""
from src.audit.logger import log_audit
from src.state.estado import estado
from src.ui.avisos_modelos import mostrar_modelos_con_error
from src.ui.evaluacion import carga
from src.ui.flujo import abrir_paso, cerrar_paso
from src.ui.validacion_cruzada import analisis, configuracion


def main():
    abrir_paso("validacion_cruzada")
    # Los modelos entrenados se guardan sin su objeto; se recuperan igual que en Evaluar
    resultados = carga.asegurar_modelos(estado.resultados_benchmarking)
    if estado.primera_vez("ACCESO_PAGINA:validacion_cruzada"):
        log_audit(
            usuario=estado.usuario,
            accion="ACCESO_PAGINA",
            entidad="validacion_cruzada",
            id_entidad="",
            detalles="Acceso a la página de Validación Cruzada",
            id_sesion=estado.sesion,
        )

    configuracion.ayuda()
    mostrar_modelos_con_error(resultados)
    elegido = configuracion.elegir(resultados)
    if elegido:
        modelo, opciones = elegido
        estado.marcar_visto("validacion_cruzada")
        analisis.mostrar(modelo, opciones, resultados)
    cerrar_paso("validacion_cruzada")


if __name__ == "__main__":
    main()
