import streamlit as st
import os
import sys
from datetime import datetime
from functools import partial

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.audit.logger import log_audit
from src.errores import ErrorDeOperacion
from src.datos.cargador import cargar_datos_desde_csv, validar_dataframe_csv
from src.database.datasets_db import guardar_dataset, listar_datasets, cargar_dataset_fisico, eliminar_dataset
from src.state import flujo
from src.state.estado import estado
from src.ui.avisos import mostrar_avisos
from src.ui.confirmacion import boton_con_confirmacion, mensaje_de_descarte
from src.ui.flujo import abrir_paso, cerrar_paso

# Centralizar obtención de usuario_id e id_sesion
usuario_id = estado.usuario_id or 1
id_sesion = estado.id_sesion

# Título y descripción de la página
def informar_fallo(accion, objeto, error):
    st.error(str(error))
    auditar_fallo(accion, objeto, error)


def auditar_fallo(accion, objeto, error):
    log_audit(
        usuario=str(usuario_id),
        accion=accion,
        entidad="carga_datos",
        id_entidad=str(objeto),
        detalles=str(error),
        id_sesion=id_sesion
    )


def borrar_dataset(ds):
    try:
        ok = eliminar_dataset(ds['id_dataset'])
    except ErrorDeOperacion as e:
        estado.guardar_aviso('datasets', 'error', str(e))
        auditar_fallo("ERROR_ELIMINAR_DATASET", ds['id_dataset'], e)
        return
    if not ok:
        estado.guardar_aviso('datasets', 'error', f"No se pudo eliminar el dataset '{ds['nombre']}'.")
        return
    estado.guardar_aviso('datasets', 'success', f"Dataset '{ds['nombre']}' eliminado.")
    log_audit(
        usuario=str(usuario_id),
        accion="ELIMINAR_DATASET",
        entidad="carga_datos",
        id_entidad=str(ds['id_dataset']),
        detalles=f"Dataset '{ds['nombre']}' eliminado.",
        id_sesion=id_sesion
    )


def cargar_csv(archivo):
    """Cargar el CSV subido. Va como acción confirmada: el diálogo se cierra al redibujar, así que
    los mensajes quedan como avisos."""
    with st.spinner("Cargando y procesando el archivo..."):
        df, _, warnings, _ = procesar_archivo_csv(archivo)
    if df is None:  # el error ya quedó avisado y auditado
        return
    estado.cargar_dataset(df, archivo.name, 'csv', datetime.now())
    estado.guardar_aviso('carga', 'success', f"Archivo '{archivo.name}' cargado exitosamente y disponible en la sesión.")
    log_audit(
        usuario=str(usuario_id),
        accion="CARGA_EXITOSA",
        entidad="carga_datos",
        id_entidad=archivo.name,
        detalles="Archivo cargado exitosamente en la sesión.",
        id_sesion=id_sesion
    )
    for warning in warnings:
        estado.guardar_aviso('carga', 'warning', warning)
    if not warnings:
        estado.guardar_aviso('carga', 'info', "Validación básica completada. Los datos parecen correctos.")


def cargar_guardado(seleccion, dataset_id):
    try:
        df = cargar_dataset_fisico(dataset_id)
    except ErrorDeOperacion as e:
        estado.guardar_aviso('carga', 'error', str(e))
        auditar_fallo("ERROR_CARGA_LOCAL", dataset_id, e)
        return
    estado.cargar_dataset(df, seleccion, 'existente', datetime.now())
    estado.guardar_aviso('carga', 'success', f"Dataset '{seleccion}' cargado.")
    log_audit(
        usuario=str(usuario_id),
        accion="CARGA_LOCAL",
        entidad="carga_datos",
        id_entidad=str(dataset_id),
        detalles=f"Dataset '{seleccion}' cargado desde los guardados.",
        id_sesion=id_sesion
    )


def soltar_dataset():
    estado.cargar_dataset(None, None, None, None)


def confirmar_reemplazo(etiqueta, key, que_cambia, al_confirmar, **opciones):
    """Botón que reemplaza el dataset: pregunta solo si hay trabajo hecho que se perdería."""
    perdido = flujo.trabajo_hecho_desde("cargar")
    boton_con_confirmacion(
        etiqueta,
        key=key,
        titulo="Reemplazar el dataset",
        mensaje=mensaje_de_descarte(que_cambia, perdido) if perdido else "",
        confirmar="Reemplazar",
        al_confirmar=al_confirmar,
        pedir=bool(perdido),
        **opciones,
    )


abrir_paso("cargar")

st.write("Cargar los datos del análisis: subir un archivo CSV nuevo o abrir un dataset guardado.")

# Sin caché: cada carga se audita y queda a nombre de la sesión que la hace
def procesar_archivo_csv(uploaded_file, **kwargs):
    """
    Procesa el archivo CSV cargado y devuelve un DataFrame y metadatos de validación
    
    Args:
        uploaded_file: El archivo CSV cargado por el usuario
        **kwargs: Parámetros adicionales para pd.read_csv
    
    Returns:
        pd.DataFrame: DataFrame con los datos procesados
        dict: Metadatos del proceso de carga
        list: Advertencias de validación
        dict: Metadatos de validación
    """
    try:
        df, metadatos = cargar_datos_desde_csv(uploaded_file, id_sesion=id_sesion, usuario=estado.usuario, **kwargs)
        warnings, metadatos_validacion = validar_dataframe_csv(df, id_sesion=id_sesion, usuario=estado.usuario)
        log_audit(
            usuario=str(usuario_id),
            accion="CARGA_DATOS",
            entidad="carga_datos",
            id_entidad=uploaded_file.name,
            detalles=f"Archivo {uploaded_file.name} procesado: {df.shape[0]} filas, {df.shape[1]} columnas",
            id_sesion=id_sesion
        )
        return df, metadatos, warnings, metadatos_validacion
    except Exception as e:
        log_audit(
            usuario=str(usuario_id),
            accion="ERROR_CARGA",
            entidad="carga_datos",
            id_entidad=uploaded_file.name,
            detalles=f"Error al procesar archivo {uploaded_file.name}: {str(e)}",
            id_sesion=id_sesion
        )
        estado.guardar_aviso('carga', 'error', f"Error al procesar el archivo: {str(e)}")
        return None, None, [], {}

# Estructura tipo notebook: secciones claras y separadores

st.header("1. Selección del origen de datos")
tipo_carga = st.selectbox(
    "Origen de los datos:",
    options=["Seleccionar una opción...", "Subir archivo CSV", "Seleccionar dataset guardado"],
    index=0,
    help="Se puede subir un archivo CSV o abrir un dataset guardado."
)
st.divider()
# Los avisos van en un contenedor: si no, al irse corren de lugar lo que sigue y los
# desplegables se cierran solos, escondiendo el mensaje que acaban de recibir
with st.container():
    mostrar_avisos('carga')

if tipo_carga == "Subir archivo CSV":
    st.header("2. Subir archivo CSV")
    uploaded_file = st.file_uploader("Archivo CSV", type=["csv"], key="file_uploader")
    confirmar_reemplazo(
        "Cargar Datos", "cargar_csv", "Cargar este archivo",
        partial(cargar_csv, uploaded_file), width="stretch", disabled=uploaded_file is None,
    )
    st.divider()

elif tipo_carga == "Seleccionar dataset guardado":
    # Sección de selección de datasets guardados
    st.header("2. Selección de dataset guardado")
    datasets = listar_datasets(id_usuario=usuario_id if isinstance(usuario_id, int) else None)
    if datasets:
        opciones = {f"{ds['nombre']} ({ds['id_dataset'][:8]}...)": ds['id_dataset'] for ds in datasets}
        seleccion = st.selectbox("Dataset guardado:", options=list(opciones.keys()))
        if seleccion:
            confirmar_reemplazo(
                "Cargar dataset seleccionado", "cargar_guardado", "Cargar este dataset",
                partial(cargar_guardado, seleccion, opciones[seleccion]), width="stretch",
            )
    else:
        st.info("No hay datasets guardados para este usuario.")
    st.divider()

# 3. Vista previa del dataset cargado
if estado.df is not None:
    df = estado.df
    if df is not None and hasattr(df, 'shape') and hasattr(df, 'head'):
        st.header("3. Vista previa del dataset cargado")
        st.markdown("""
        Primeras filas del dataset, para una inspección rápida. El paso siguiente es validar los datos.
        """)
        st.write(f"**Archivo cargado:** `{estado.filename}`")
        st.write(f"- **Filas:** {df.shape[0]}  |  **Columnas:** {df.shape[1]}")
        st.dataframe(df.head(10), width="stretch", hide_index=True, alt="Primeras filas del dataset cargado")
        st.divider()
        # Opción para guardar el dataset cargado
        if tipo_carga == "Subir archivo CSV":
            with st.expander("Guardar dataset", icon=":material/save:", expanded=False):
                nombre_dataset = st.text_input("Nombre del dataset", value=estado.filename or "")
                descripcion_dataset = st.text_area("Descripción", value="")
                guardar_btn = st.button("Guardar", width="stretch", disabled=not nombre_dataset)
                if guardar_btn:
                    id_usuario_creador = estado.usuario_id or 1
                    df = estado.df
                    if df is not None:
                        try:
                            guardar_dataset(
                                nombre_dataset,
                                descripcion_dataset,
                                id_usuario_creador,
                                df,
                                id_sesion=id_sesion,
                                usuario=str(usuario_id)
                            )
                        except ErrorDeOperacion as e:
                            informar_fallo("ERROR_GUARDAR_DATASET", nombre_dataset, e)
                        else:
                            st.success("Dataset guardado exitosamente.")
                            log_audit(
                                usuario=str(usuario_id),
                                accion="GUARDAR_DATASET",
                                entidad="carga_datos",
                                id_entidad=nombre_dataset,
                                detalles="Dataset guardado.",
                                id_sesion=id_sesion
                            )
                    else:
                        st.error("No hay datos cargados para guardar.")

        # Mostrar los datasets guardados (listado y opción de eliminar)
        with st.container():
            mostrar_avisos('datasets')
        with st.expander("Datasets guardados", icon=":material/folder_open:", expanded=False):
            id_usuario_creador = estado.usuario_id
            datasets = listar_datasets(id_usuario=id_usuario_creador)
            if datasets:
                for ds in datasets:
                    st.write(f"- **{ds['nombre']}** — {ds.get('descripcion', '')} | Filas: {ds.get('filas', '?')} | Columnas: {ds.get('columnas', '?')}")
                    boton_con_confirmacion(
                        f"Eliminar '{ds['nombre']}'",
                        icon=":material/delete:",
                        key=f"eliminar_{ds['id_dataset']}",
                        titulo="Eliminar dataset",
                        mensaje=(
                            f"Se va a eliminar el dataset **{ds['nombre']}** ({ds.get('filas', '?')} filas, "
                            f"{ds.get('columnas', '?')} columnas) con su archivo. No se puede deshacer."
                        ),
                        confirmar="Eliminar",
                        al_confirmar=partial(borrar_dataset, ds),
                    )
            else:
                st.info("No hay datasets guardados para este usuario.")
    # Botones de acción al final de la página
    st.divider()
    confirmar_reemplazo("Cargar un dataset diferente", "soltar_dataset", "Cambiar de dataset", soltar_dataset,
                        icon=":material/swap_horiz:")

cerrar_paso("cargar")
