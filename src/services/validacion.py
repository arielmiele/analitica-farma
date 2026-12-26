"""
Validación de un dataset y su registro en auditoría.

La usan Validar Datos y Analizar Calidad: el resultado se audita cuando se valida,
no cada vez que se muestra.
"""
from src.audit.logger import log_audit
from src.datos.validador import problemas, validar_fechas, validar_tipos_datos


def validar_dataset(df, filename, usuario, id_sesion):
    """
    Returns:
        tuple: (errores_tipo, errores_fecha)
    """
    def registrar(accion, detalles):
        log_audit(usuario=usuario, accion=accion, entidad="validacion_datos",
                  id_entidad=filename, detalles=detalles, id_sesion=id_sesion)

    registrar("INICIO_VALIDACION", f"Iniciando validación de datos para {filename}")
    errores_tipo = validar_tipos_datos(df, usuario=usuario, id_sesion=id_sesion)
    errores_fecha = validar_fechas(df, usuario=usuario, id_sesion=id_sesion)

    total = len(problemas(errores_tipo + errores_fecha))
    if total == 0:
        registrar("VALIDACION_EXITOSA", f"Validación completa sin errores para {filename}")
    else:
        registrar("VALIDACION_ERRORES", f"Validación completada con {total} errores para {filename}")
    return errores_tipo, errores_fecha
