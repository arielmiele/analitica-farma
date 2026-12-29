import streamlit as st
import os
import sys

# Agregar el directorio src al path para poder importar los módulos
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

# Importar módulos de la aplicación
from src.audit.logger import log_audit
from src.datos.transformador import (
    TIPO_POR_OPCION,
    corregir_tipo_datos,
    extraer_variables_fecha
)
from src.datos.limpiador import (
    detectar_duplicados
)
from src.datos.formateador import persistir_dataframe
from src.datos.validador import problemas
from src.services.validacion import validar_dataset
from src.state import flujo
from src.state.estado import estado
from src.ui.avisos import mostrar_avisos
from src.ui.etiquetas import contar
from src.ui.confirmacion import boton_con_confirmacion, confirmar_accion, mensaje_de_descarte
from src.ui.flujo import abrir_paso, cerrar_paso

def eliminar_duplicados():
    try:
        df_sin_duplicados = estado.df.drop_duplicates()
        # Antes de persistir, que reemplaza estado.df
        filas_eliminadas = len(estado.df) - len(df_sin_duplicados)
        resultado = persistir_dataframe(df_sin_duplicados, st.session_state, usuario=estado.usuario, id_sesion=estado.sesion)
        if not resultado['success']:
            estado.guardar_aviso('duplicados', 'error', f"Error al actualizar el DataFrame tras eliminar duplicados: {resultado['message']}")
            return
        estado.invalidar("datos")
        estado.guardar_aviso('duplicados', 'success', f"Se eliminaron {filas_eliminadas} filas duplicadas. Quedan {len(df_sin_duplicados)}.")
        log_audit(
            usuario=estado.usuario,
            accion="ELIMINACION_DUPLICADOS",
            entidad="validacion_datos",
            id_entidad=estado.filename,
            detalles="Registros duplicados eliminados",
            id_sesion=estado.sesion
        )
    except Exception as e:
        # Se muestra en la página: el diálogo se cierra y redibuja
        estado.guardar_aviso('duplicados', 'error', f"Error al eliminar duplicados: {str(e)}")


def aplicar_correcciones(seleccion):
    """Args: seleccion (list): pares (columna, tipo de destino) marcados en el formulario."""
    with st.spinner("Aplicando correcciones..."):
        df_corregido = estado.df.copy()
        correcciones_aplicadas = []
        for columna, tipo_destino in seleccion:
            try:
                df_corregido = corregir_tipo_datos(df_corregido, columna, tipo_destino, usuario=estado.usuario, id_sesion=estado.sesion)
                mensaje = f"Corregido tipo de dato en columna {columna} a {tipo_destino}"
                correcciones_aplicadas.append(mensaje)
                log_audit(
                    usuario=estado.usuario,
                    accion="CORRECCION_TIPO",
                    entidad="validacion_datos",
                    id_entidad=estado.filename,
                    detalles=mensaje,
                    id_sesion=estado.sesion
                )
            except Exception as e:
                estado.guardar_aviso('correcciones', 'error', f"Error al corregir tipo de dato en columna {columna}: {str(e)}")
                log_audit(
                    usuario=estado.usuario,
                    accion="ERROR_CORRECCION",
                    entidad="validacion_datos",
                    id_entidad=estado.filename,
                    detalles=f"Error al corregir tipo de {columna}: {str(e)}",
                    id_sesion=estado.sesion
                )
        if not correcciones_aplicadas:
            return
        resultado = persistir_dataframe(df_corregido, st.session_state, usuario=estado.usuario, id_sesion=estado.sesion)
        if resultado['success']:
            estado.invalidar("datos")
            estado.guardar_aviso('correcciones', 'success', f"Se aplicaron {len(correcciones_aplicadas)} correcciones con éxito. {resultado['message']}")
        else:
            estado.guardar_aviso('correcciones', 'error', f"Error al actualizar el DataFrame: {resultado['message']}")
        estado.validacion_realizada = False


def extraer_variables(columna, variables):
    with st.spinner("Extrayendo variables derivadas de la fecha..."):
        try:
            df_nuevo = extraer_variables_fecha(
                estado.df, columna,
                id_sesion=estado.sesion, usuario=estado.usuario, variables=variables
            )
            resultado = persistir_dataframe(df_nuevo, st.session_state, usuario=estado.usuario, id_sesion=estado.sesion)
            if not resultado['success']:
                estado.guardar_aviso('extraccion', 'error', f"Error al actualizar el DataFrame: {resultado['message']}")
                return
            estado.invalidar("datos")
            columnas_extraidas = [f"{columna}_{v}" for v in variables]
            estado.guardar_aviso('extraccion', 'success', f"Columnas extraídas: {', '.join(columnas_extraidas)}. El dataset tiene ahora {df_nuevo.shape[1]} columnas.")
            log_audit(
                usuario=estado.usuario,
                accion="EXTRACCION_FECHA_UI",
                entidad="validacion_datos",
                id_entidad=estado.filename,
                detalles=f"Extraídas variables {variables} de {columna}",
                id_sesion=estado.sesion
            )
        except Exception as e:
            estado.guardar_aviso('extraccion', 'error', f"Error al extraer variables derivadas: {str(e)}")


# Título y descripción de la página
abrir_paso("validar")

st.markdown("""
Validación automática de los tipos de datos y los formatos de fecha, para detectar errores de forma temprana.
""")

usuario = estado.usuario
id_sesion = estado.sesion
# Lo que descarta modificar los datos. Desde «validar»: la validación se repite sola, no se pierde
perdido = flujo.trabajo_hecho_desde("validar")
# === SECCIÓN 1: Información del dataset ===
st.subheader("Información del dataset")
st.success(f"Archivo: {estado.filename}")
st.write(f"Dimensiones: {estado.df.shape[0]} filas × {estado.df.shape[1]} columnas")
st.divider()

# === SECCIÓN 2: Explicación y validación ===
st.subheader("Validación automática de datos")
st.markdown("""
La validación corre sola al entrar a la página:
1. **Tipos de datos**: que las columnas tengan tipos coherentes.
2. **Formatos de fecha**: que no haya fechas inconsistentes.
Sirve para detectar problemas que podrían afectar el rendimiento de los modelos.
""")
# Ejecutar validación automática al cargar la página o al cambiar el DataFrame
if (
    not estado.validacion_realizada
    and estado.df is not None
):
    with st.spinner("Validando datos automáticamente..."):
        errores_tipo, errores_fecha = validar_dataset(estado.df, estado.filename, usuario, id_sesion)
        estado.errores_tipo = errores_tipo
        estado.errores_fecha = errores_fecha
        estado.validacion_realizada = True
        # No st.rerun() aquí para evitar bucles infinitos

# === SECCIÓN 3: Resultados de validación ===
if estado.validacion_realizada:
    st.divider()
    st.subheader("Resultados de validación")
    mostrar_avisos('correcciones')
    total_errores = len(problemas(estado.errores_tipo + estado.errores_fecha))
    if total_errores == 0:
        st.success("No se detectaron problemas en la estructura de los datos. La validación es correcta.")
        estado.validacion_completa = True
    else:
        st.error(f"Hay {contar(total_errores, 'problema', 'problemas')} para revisar.")
    # Mostrar detalles de errores por tipo
    with st.expander("Problemas de tipos de datos", expanded=len(estado.errores_tipo) > 0):
        if len(estado.errores_tipo) == 0:
            st.info("No se detectaron problemas en los tipos de datos.")
        else:
            st.write(f"{contar(len(estado.errores_tipo), 'problema', 'problemas')}:")
            for error in estado.errores_tipo:
                st.warning(f"**{error['columna']}**: {error['mensaje']}")
                if 'sugerencia' in error:
                    st.info(f"Sugerencia: {error['sugerencia']}")
    with st.expander("Validación de columnas de fecha para ML", expanded=len(estado.errores_fecha) > 0):
        if len(estado.errores_fecha) == 0:
            st.info("No se detectaron problemas en las columnas de fecha.")
        else:
            advertencias = problemas(estado.errores_fecha)
            if advertencias:
                st.write(f"{contar(len(advertencias), 'advertencia', 'advertencias')}:")
            for error in estado.errores_fecha:
                if error.get('informativo'):
                    st.info(f"**{error['columna']}**: {error['mensaje']}")
                    continue
                st.warning(f"**{error['columna']}**: {error['mensaje']}")
                if 'sugerencia' in error:
                    st.info(f"Sugerencia: {error['sugerencia']}")
                if 'ejemplos' in error:
                    st.text(f"Ejemplos encontrados: {', '.join(error['ejemplos'])}")

    # === SECCIÓN 4: Corrección de errores ===
    if total_errores > 0:
        st.divider()
        st.subheader("Corrección automática de problemas")
        with st.form(key="form_correcciones"):
            # Correcciones de tipos de datos
            if len(estado.errores_tipo) > 0:
                st.write("#### Correcciones de tipos de datos")
                for i, error in enumerate(estado.errores_tipo):
                    # Sin opciones no hay nada que aplicar (p. ej., un fallo de la propia validación)
                    if 'opciones' not in error:
                        continue
                    key = f"tipo_{i}"
                    error['aplicar'] = st.checkbox(
                        f"Corregir {error['columna']}: {error['mensaje']}",
                        value=True,
                        key=key
                    )
                    error['opcion_seleccionada'] = st.selectbox(
                        f"Corrección para {error['columna']}",
                        options=error['opciones'],
                        # La última opción convierte: con «Mantener» el botón de aplicar no haría nada
                        index=len(error['opciones']) - 1,
                        key=f"{key}_opcion"
                    )
            # Botones del formulario
            st.write("#### Aplicar correcciones")
            col1, col2 = st.columns(2)
            with col1:
                cancelar = st.form_submit_button("Cancelar", icon=":material/close:", width="stretch")
            with col2:
                aplicar = st.form_submit_button("Aplicar correcciones seleccionadas", icon=":material/check:", width="stretch")
        # Procesar resultados del formulario
        if cancelar:
            estado.validacion_realizada = False
            st.rerun()
        # Las opciones "Mantener" no tienen tipo de destino
        seleccion = [
            (error['columna'], TIPO_POR_OPCION[error['opcion_seleccionada']])
            for error in estado.errores_tipo
            if error.get('aplicar') and TIPO_POR_OPCION.get(error.get('opcion_seleccionada'))
        ]
        if aplicar and not seleccion:
            st.warning("No hay correcciones marcadas para aplicar.")
        confirmar_accion(
            aplicar and bool(seleccion),
            key="aplicar_correcciones",
            titulo="Aplicar correcciones",
            mensaje=mensaje_de_descarte("Aplicar las correcciones", perdido) if perdido else "",
            confirmar="Aplicar y descartar",
            al_confirmar=lambda: aplicar_correcciones(seleccion),
            pedir=bool(perdido),
        )

# === SECCIÓN 5: Análisis automático de duplicados ===
st.divider()
st.subheader("Análisis automático de duplicados")
st.markdown("""
Se buscan registros duplicados considerando todas las columnas del dataset.
""")
mostrar_avisos('duplicados')
if estado.duplicados_info is None:
    with st.spinner("Analizando duplicados..."):
        columnas_seleccionadas = estado.df.columns.tolist()
        estado.duplicados_info = detectar_duplicados(
            estado.df, id_sesion=id_sesion, usuario=usuario, columnas=columnas_seleccionadas
        )
        log_audit(
            usuario=usuario,
            accion="DETECCION_DUPLICADOS",
            entidad="validacion_datos",
            id_entidad=estado.filename,
            detalles="Detección de duplicados en todas las columnas",
            id_sesion=id_sesion
        )
info = estado.duplicados_info
if info is not None and 'error' in info and info['error']:
    st.error(f"Error al detectar duplicados: {info['error']}")
else:
    st.write("#### Resumen de duplicados encontrados")
    if info is not None and info.get('cantidad', 0) == 0:
        st.success("No se detectaron registros duplicados en el dataset.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            cantidad_duplicados = info['cantidad'] if info is not None and 'cantidad' in info else 0
            st.metric("Registros duplicados", f"{cantidad_duplicados} filas")
        with col2:
            porcentaje_duplicados = info['porcentaje'] if info is not None and 'porcentaje' in info else 0
            st.metric("Porcentaje del total", f"{porcentaje_duplicados:.2f}%")
        if info is not None and 'grupos_duplicados' in info and info['grupos_duplicados'] is not None and not info['grupos_duplicados'].empty:
            st.write("#### Grupos de registros duplicados")
            st.write(f"Se encontraron {len(info['grupos_duplicados'])} grupos con registros duplicados:")
            st.dataframe(info['grupos_duplicados'], hide_index=True, alt="Valores repetidos y cuántas veces aparece cada grupo")
        st.write("#### Ejemplos de registros duplicados")
        if info is not None and 'indices' in info and info['indices'] is not None and len(info['indices']) > 0:
            muestra_indices = info['indices'][:min(5, len(info['indices']))]
            df_duplicados = estado.df.loc[muestra_indices]
            st.write(f"Mostrando {len(df_duplicados)} ejemplos de registros duplicados:")
            st.dataframe(df_duplicados, alt="Ejemplos de filas duplicadas, con su número de fila")
        repetidas = int(estado.df.duplicated().sum())
        mensaje = (
            f"Se van a eliminar **{repetidas} filas** repetidas de **{estado.filename}**: queda una de "
            f"cada grupo, {len(estado.df) - repetidas} en total. Para recuperarlas hay que volver a "
            "cargar el dataset."
        )
        if perdido:
            mensaje += "\n\n" + mensaje_de_descarte("Además, eliminar duplicados", perdido)
        boton_con_confirmacion(
            "Eliminar duplicados",
            key="eliminar_duplicados",
            titulo="Eliminar duplicados",
            mensaje=mensaje,
            confirmar="Eliminar",
            al_confirmar=eliminar_duplicados,
            width="stretch",
        )

# === SECCIÓN: Extracción de variables derivadas de fechas ===
# Buscar columnas de fecha válidas para extracción
columnas_fecha_validas = [e['columna'] for e in estado.errores_fecha if e.get('derivable')]
if columnas_fecha_validas:
    st.divider()
    st.subheader("Extraer variables derivadas de fechas")
    st.markdown("""
    Se pueden crear variables como año, mes, día, día de la semana o semana a partir de las columnas de fecha válidas para ML.
    """)
    columna_seleccionada = st.selectbox(
        "Columna de fecha para extraer variables:",
        columnas_fecha_validas,
        key="columna_fecha_extraer"
    )
    variables_disponibles = [
        'anio', 'mes', 'dia', 'dia_semana', 'nombre_dia', 'nombre_mes',
        'dia_anio', 'semana', 'es_fin_de_semana', 'fecha_epoch'
    ]
    variables_seleccionadas = st.multiselect(
        "Variables a extraer:",
        variables_disponibles,
        default=['anio', 'mes', 'dia', 'dia_semana']
    )
    boton_con_confirmacion(
        "Extraer variables derivadas", icon=":material/add:",
        key="extraer_variables",
        titulo="Extraer variables derivadas",
        mensaje=mensaje_de_descarte("Extraer variables", perdido) if perdido else "",
        confirmar="Extraer y descartar",
        al_confirmar=lambda: extraer_variables(columna_seleccionada, variables_seleccionadas),
        pedir=bool(perdido),
        width="stretch",
        disabled=not variables_seleccionadas,
    )
    mostrar_avisos('extraccion')

# === Continuar: siempre disponible; los problemas pendientes no impiden seguir ===
st.divider()
duplicadas = (estado.duplicados_info or {}).get("cantidad", 0)
avisos = len(problemas(estado.errores_tipo + estado.errores_fecha))
if avisos or duplicadas:
    st.warning(
        f"Pendiente de revisar: {contar(avisos, 'aviso', 'avisos')} de validación y "
        f"{contar(duplicadas, 'fila duplicada', 'filas duplicadas')}. "
        "Se puede continuar igualmente, pero conviene revisarlos antes de configurar el modelo."
    )
cerrar_paso("validar")
