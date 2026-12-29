import streamlit as st
from src.audit.logger import log_audit
from src.datos.validador import problemas
from src.errores import ErrorDeOperacion
from src.services.calidad import resumir
from src.services.validacion import validar_dataset
from src.state.estado import estado
from src.ui import calidad
from src.ui.avisos import mostrar_avisos
from src.ui.etiquetas import contar
from src.ui.flujo import abrir_paso, cerrar_paso

usuario_id = estado.usuario

abrir_paso("analizar")
st.markdown("""
Análisis exploratorio del dataset: estructura, calidad y relaciones de los datos antes de modelar.
""")

# abrir_paso ya detuvo la página si faltan los datos o la validación
if not estado.validacion_completa:
    # Auto-ejecutar validación si los datos están cargados pero no validados
    with st.spinner("Ejecutando validación automática de datos..."):
        errores_tipo, errores_fecha = validar_dataset(estado.df, estado.filename, usuario_id, estado.sesion)
        estado.errores_tipo = errores_tipo
        estado.errores_fecha = errores_fecha
        estado.validacion_realizada = True
        estado.validacion_completa = True
    errores_tipo, errores_fecha = problemas(errores_tipo), problemas(errores_fecha)
    if errores_tipo or errores_fecha:
        estado.guardar_aviso('calidad', 'warning', f"Para revisar: {contar(len(errores_tipo), 'problema', 'problemas')} de tipo y "
                              f"{contar(len(errores_fecha), 'problema', 'problemas')} de fecha. Se pueden corregir en «Validar datos».")
    st.rerun()
else:
    df = estado.df
    st.write(f"### Dataset: {estado.filename}")
    st.write(f"Dimensiones: {df.shape[0]} filas × {df.shape[1]} columnas")
    st.write("---")
    mostrar_avisos('calidad')
    # Una vez por dataset cargado
    if estado.primera_vez(f"EDA_INICIO:{estado.filename}:{estado.upload_timestamp}"):
        log_audit(
            usuario=usuario_id,
            accion="EDA_INICIO",
            entidad="analisis_calidad",
            id_entidad=estado.filename,
            detalles="Inicio de análisis exploratorio de datos.",
            id_sesion=estado.sesion
        )

    calidad.mostrar(df)

    # Una vez por dataset, también si falló: cambiar los datos descarta las dos claves
    if estado.calidad_datos is None and estado.error_calidad is None:
        try:
            estado.registrar_calidad(resumir(df, usuario_id, estado.sesion))
        except ErrorDeOperacion as e:
            estado.error_calidad = str(e)
    if estado.error_calidad:
        st.error(f"{estado.error_calidad}. El reporte no incluirá el resumen de calidad.")

cerrar_paso("analizar")
