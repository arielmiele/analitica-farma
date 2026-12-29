import streamlit as st
import os
import sys
from datetime import datetime

# Agregar el directorio src al path para poder importar los módulos
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

# Importar módulos de la aplicación
from src.audit.logger import log_audit
from src.datos.validador import identificadores_de_texto, validar_estructura, validar_variable_objetivo
from src.modelos.configurador import guardar_configuracion_modelo
from src.state import flujo
from src.state.estado import estado
from src.ui.avisos import mostrar_avisos
from src.ui.configuracion import aviso_sin_confirmar
from src.ui.confirmacion import boton_con_confirmacion, mensaje_de_descarte
from src.ui.flujo import abrir_paso, cerrar_paso
from src.ui import etiquetas

# Id numérico del usuario para la trazabilidad
try:
    usuario_id = int(estado.usuario)
except (ValueError, TypeError):
    usuario_id = 0  # Valor por defecto si no es convertible a int


def confirmar_seleccion():
    """
    Guardar la configuración elegida. Corre como acción confirmada: la página se redibuja después,
    así que un error queda como aviso.
    """
    configuracion = {
        "tipo_problema": estado.borrador_tipo,
        "variable_objetivo": estado.borrador_objetivo,
        "variables_predictoras": estado.borrador_predictoras,
        "fecha_configuracion": datetime.now().isoformat()
    }
    estructura_valida, mensaje_estructura = validar_estructura(
        estado.df,
        configuracion,
        usuario=usuario_id,
        id_sesion=estado.sesion,
        es_nuevo=estado.primera_vez_con_estos_datos
    )
    if not estructura_valida:
        estado.guardar_aviso('configuracion', 'error', f"{mensaje_estructura}")
        return

    # Los modelos entrenados con otra configuración dejan de valer
    if estado.confirmar_configuracion(
        configuracion["tipo_problema"], configuracion["variable_objetivo"], configuracion["variables_predictoras"]
    ):
        log_audit(
            usuario=usuario_id,
            accion="INVALIDAR_BENCHMARKING",
            entidad="configurar_datos",
            id_entidad=estado.filename,
            detalles="Benchmarking invalidado: cambió la configuración del modelado",
            id_sesion=estado.sesion
        )

    guardar_configuracion_modelo(configuracion, usuario=usuario_id, id_usuario=usuario_id, id_sesion=estado.sesion)
    estado.configuracion_validada = True
    estado.paso_configuracion = 2
    log_audit(
        usuario=usuario_id,
        accion="CONFIGURACION_VARIABLES",
        entidad="configurar_datos",
        id_entidad=estado.filename,
        detalles=f"Variable objetivo: {estado.variable_objetivo}, Predictoras: {estado.variables_predictoras}",
        id_sesion=estado.sesion
    )


# Título y descripción de la página
abrir_paso("configurar")
mostrar_avisos('configuracion')

st.markdown("""
Definir el tipo de problema, la variable objetivo y las variables predictoras del modelo.
""")

# Mostrar información del dataset cargado
st.write(f"### Dataset cargado: {estado.filename}")
st.write(f"Dimensiones: {estado.df.shape[0]} filas × {estado.df.shape[1]} columnas")

# Pasos de configuración
if estado.paso_configuracion == 0:
    # Paso inicial: Explicación y selección de tipo de problema
    st.write("### Tipo de problema")
    st.markdown("""
    Primero hay que definir qué tipo de problema se quiere resolver:
    
    - **Regresión**: Para predecir valores numéricos continuos (ej. temperatura, rendimiento, concentración)
    - **Clasificación**: Para predecir categorías o clases (ej. cumple/no cumple, tipo de defecto)
    """)
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Regresión", icon=":material/show_chart:", width="stretch"):
            estado.borrador_tipo = "regresion"
            estado.paso_configuracion = 1
            log_audit(usuario=usuario_id, accion="SELECCION_TIPO_PROBLEMA", entidad="configurar_datos", id_entidad=estado.filename, detalles="Usuario seleccionó problema de regresión", id_sesion=estado.sesion)
            st.rerun()
            
    with col2:
        if st.button("Clasificación", icon=":material/category:", width="stretch"):
            estado.borrador_tipo = "clasificacion"
            estado.paso_configuracion = 1
            log_audit(usuario=usuario_id, accion="SELECCION_TIPO_PROBLEMA", entidad="configurar_datos", id_entidad=estado.filename, detalles="Usuario seleccionó problema de clasificación", id_sesion=estado.sesion)
            st.rerun()
            
elif estado.paso_configuracion == 1:        
    # Paso de mapeo: Selección de variable objetivo y variables predictoras
    tipo_problema_cap = etiquetas.problema(estado.borrador_tipo)
    st.write(f"### Variables para {tipo_problema_cap}")
    
    # Información específica según el tipo de problema
    if estado.borrador_tipo == "regresion":
        st.info("Seleccionar una variable numérica continua como objetivo del modelo de regresión.")
        # Filtrar solo columnas numéricas para regresión
        columnas_candidatas = estado.df.select_dtypes(include=['number']).columns.tolist()
        if not columnas_candidatas:
            st.error("No se encontraron columnas numéricas en el dataset. Una regresión requiere una variable objetivo numérica.")
            if st.button("Volver atrás", icon=":material/arrow_back:", width="stretch"):
                estado.paso_configuracion = 0
                estado.borrador_tipo = None
                st.rerun()
    else:  # clasificación
        st.info("Seleccionar una variable categórica como objetivo del modelo de clasificación.")
        # Para clasificación permitimos cualquier tipo de columna
        columnas_candidatas = estado.df.columns.tolist()
    
    # Selección de variable objetivo (solo una)
    st.write("#### Variable objetivo")
    # Al volver a este paso, los selectores arrancan con lo que ya se había elegido
    if "config_objetivo" not in st.session_state and estado.borrador_objetivo in columnas_candidatas:
        st.session_state.config_objetivo = estado.borrador_objetivo
    variable_objetivo = st.selectbox(
        "Variable a predecir:",
        options=columnas_candidatas,
        index=None,
        placeholder="Seleccionar una variable objetivo...",
        key="config_objetivo"
    )
    
    # Si se seleccionó una variable objetivo
    if variable_objetivo:
        estado.borrador_objetivo = variable_objetivo
        
        # Mostrar variables predictoras disponibles (excluyendo la objetivo)
        st.write("#### Variables predictoras")
        variables_disponibles = [col for col in estado.df.columns if col != variable_objetivo]
        
        # Una clave por objetivo: al cambiarlo, cambian las opciones
        clave_predictoras = f"config_predictoras_{variable_objetivo}"
        # Un identificador (fecha o texto) no aporta al modelo
        de_fecha = [e["columna"] for e in estado.errores_fecha if e.get("es_identificador")]
        de_texto = identificadores_de_texto(estado.df)
        identificadores = [c for c in variables_disponibles if c in de_fecha or c in de_texto]
        if clave_predictoras not in st.session_state:
            previas = [c for c in estado.borrador_predictoras or [] if c in variables_disponibles]
            sugeridas = [c for c in variables_disponibles if c not in identificadores]
            # Si se habían vaciado, al volver siguen vacías
            vaciadas = estado.borrador_predictoras == []
            st.session_state[clave_predictoras] = [] if vaciadas else previas or sugeridas

        # Multiselect para variables predictoras
        variables_seleccionadas = st.multiselect(
            "Variables que se usarán para predecir:",
            options=variables_disponibles,
            key=clave_predictoras,
            placeholder="Seleccionar al menos una variable predictora..."
        )
        
        omitidas = [c for c in identificadores if c not in variables_seleccionadas]
        if omitidas:
            st.caption(f"No se preseleccionó {', '.join(f'`{c}`' for c in omitidas)}: casi todos sus valores son distintos, parece un identificador.")

        estado.borrador_predictoras = variables_seleccionadas
        
        # Botones de navegación
        col1, col2 = st.columns([1, 2])
        with col1:
            if st.button("Cambiar tipo de problema", icon=":material/arrow_back:", width="stretch"):
                estado.paso_configuracion = 0
                estado.borrador_tipo = None
                st.rerun()
        
        with col2:
            # Validación antes de continuar
            if len(variables_seleccionadas) == 0:
                st.error("Hay que seleccionar al menos una variable predictora.")
            else:
                # Validar configuración
                es_valida, mensaje = validar_variable_objetivo(
                    estado.df, 
                    variable_objetivo, 
                    estado.borrador_tipo,
                    usuario=usuario_id,
                    id_sesion=estado.sesion,
                    es_nuevo=estado.primera_vez_con_estos_datos
                )
                
                if not es_valida:
                    st.error(f"{mensaje}")
                else:
                    cambia = estado.cambia_la_configuracion(
                        estado.borrador_tipo, variable_objetivo, variables_seleccionadas
                    )
                    perdido = flujo.trabajo_hecho_desde("configurar") if cambia else []
                    boton_con_confirmacion(
                        "Confirmar selección", icon=":material/check:",
                        key="confirmar_configuracion",
                        titulo="Cambiar la configuración",
                        mensaje=mensaje_de_descarte("Esta configuración es distinta de la anterior y", perdido) if perdido else "",
                        confirmar="Confirmar y descartar",
                        al_confirmar=confirmar_seleccion,
                        pedir=bool(perdido),
                        width="stretch",
                    )
    else:
        st.warning("Hay que seleccionar una variable objetivo para continuar.")
        
elif estado.paso_configuracion == 2:
    # Resumen de configuración y próximos pasos
    st.write("### :material/check_circle: Configuración completada correctamente")
      # Mostrar resumen de configuración
    st.write("#### Resumen de configuración:")
    
    col1, col2 = st.columns(2)
    with col1:
        tipo_problema_cap = etiquetas.problema(estado.tipo_problema)
        st.write(f"**Tipo de problema:** {tipo_problema_cap}")
        st.write(f"**Variable objetivo:** {estado.variable_objetivo}")
    
    with col2:
        # Mostrar estadísticas de la variable objetivo
        if estado.tipo_problema == "regresion":
            st.write("**Estadísticas de la variable objetivo:**")
            stats = estado.df[estado.variable_objetivo].describe()
            st.write(f"- Min: {stats['min']:.2f}")
            st.write(f"- Max: {stats['max']:.2f}")
            st.write(f"- Media: {stats['mean']:.2f}")
            st.write(f"- Desv. Estándar: {stats['std']:.2f}")
        else:  # clasificación
            st.write("**Distribución de clases:**")
            clase_counts = estado.df[estado.variable_objetivo].value_counts()
            for clase, count in clase_counts.items():
                st.write(f"- {clase}: {count} ({count/len(estado.df)*100:.1f}%)")
      # Mostrar variables predictoras
    st.write(f"**Variables predictoras seleccionadas ({len(estado.variables_predictoras)}):**")
    if len(estado.variables_predictoras) > 10:
        st.write(", ".join(estado.variables_predictoras[:10]) + f" y {len(estado.variables_predictoras)-10} más...")
    else:
        st.write(", ".join(estado.variables_predictoras))
      
    if st.button("Modificar configuración", icon=":material/edit:"):
        estado.copiar_vigente_al_borrador()
        estado.paso_configuracion = 1
        estado.configuracion_validada = False
        st.rerun()

# Después de los controles, para que no quede un redibujo atrasado respecto de lo elegido
if estado.paso_configuracion < 2:
    aviso_sin_confirmar()

cerrar_paso("configurar")
