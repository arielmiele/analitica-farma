"""
Estado de la sesión: único lugar donde se definen las claves de negocio.

Las páginas leen y escriben `estado.<clave>`; debajo sigue estando st.session_state,
con el mismo nombre. Las claves de widgets quedan en cada página.
"""
import pandas as pd
import streamlit as st


class _Clave:
    """Una clave de st.session_state. Leerla no la crea: si falta, devuelve el valor por defecto."""

    def __init__(self, defecto=None):
        self._defecto = defecto

    def __set_name__(self, clase, nombre):
        self.nombre = nombre

    def __get__(self, estado, clase=None):
        if estado is None:
            return self
        if self.nombre in st.session_state:
            return st.session_state[self.nombre]
        return self._defecto() if callable(self._defecto) else self._defecto

    def __set__(self, estado, valor):
        st.session_state[self.nombre] = valor


# Lo que depende de cada etapa. Al cambiar una, se borra lo suyo y lo de las siguientes.
_TRAS_EXPLICACION = ("reporte_generado", "resultado_reporte", "id_reporte", "error_guardar")
_TRAS_MODELO = ("interpretabilidad", "explicacion_vista", "predicciones") + _TRAS_EXPLICACION  # cambió el modelo final
_TRAS_ENTRENAMIENTO = ("modelo_recomendado", "modelo_elegido", "validacion_cruzada", "pasos_vistos") + _TRAS_MODELO
_TRAS_CONFIGURACION = (
    "resultados_benchmarking", "datos_pre_entrenamiento", "paso_entrenamiento",
) + _TRAS_ENTRENAMIENTO
_TRAS_DATOS = (
    "validacion_realizada", "validacion_completa", "errores_tipo", "errores_fecha",
    "duplicados_info", "calidad_datos", "error_calidad", "target_col", "comparativo_pedido",
    "variable_objetivo", "variables_predictoras", "tipo_problema",
    "paso_configuracion", "configuracion_validada", "configuracion_confirmada",
    "borrador_tipo", "borrador_objetivo", "borrador_predictoras", "eventos_de_datos",
) + _TRAS_CONFIGURACION

_DEPENDIENTES = {
    "datos": _TRAS_DATOS,
    "configuracion": _TRAS_CONFIGURACION,
    "entrenamiento": _TRAS_ENTRENAMIENTO,
    "modelo": _TRAS_MODELO,
    "explicacion": _TRAS_EXPLICACION,
}


class Estado:
    # Usuario y sesión (los escribe SessionManager)
    logged_in = _Clave(False)
    usuario_id = _Clave()
    usuario_nombre = _Clave()
    usuario_rol = _Clave()
    usuario_email = _Clave()
    debe_cambiar_password = _Clave(False)  # entró con una contraseña temporal
    id_sesion = _Clave()
    password_temporal = _Clave()  # (correo, contraseña) recién generada; se borra al mostrarla

    # Dataset activo
    df = _Clave()
    filename = _Clave()
    upload_timestamp = _Clave()
    metodo_carga = _Clave()

    # Validación y calidad
    validacion_realizada = _Clave(False)
    validacion_completa = _Clave(False)
    errores_tipo = _Clave(list)
    errores_fecha = _Clave(list)
    duplicados_info = _Clave()
    calidad_datos = _Clave()
    error_calidad = _Clave()  # por qué no hay resumen; evita reintentarlo en cada redibujo
    target_col = _Clave()  # solo para los gráficos exploratorios de Analizar Calidad
    comparativo_pedido = _Clave()  # (objetivo, explicativas) de los gráficos que se pidieron ahí

    # Configuración del modelado
    variable_objetivo = _Clave()
    variables_predictoras = _Clave(list)
    tipo_problema = _Clave()
    paso_configuracion = _Clave(0)  # 0: tipo, 1: variables, 2: resumen
    configuracion_validada = _Clave(False)
    configuracion_confirmada = _Clave()  # con la que valen los resultados actuales
    # Lo que se está editando en Configurar. No vale para el resto de la app hasta confirmarlo
    borrador_tipo = _Clave()
    borrador_objetivo = _Clave()
    borrador_predictoras = _Clave()  # None: sin elegir todavía; []: se vaciaron a propósito

    # Entrenamiento y lo que sale de él
    paso_entrenamiento = _Clave()
    datos_pre_entrenamiento = _Clave()
    resultados_benchmarking = _Clave()
    resultados_descartados = _Clave(False)
    total_entrenamientos = _Clave(0)
    ultimo_entrenamiento = _Clave()
    modelo_recomendado = _Clave()
    modelo_elegido = _Clave()  # el que el usuario marcó con «Seleccionar»
    interpretabilidad = _Clave()
    explicacion_vista = _Clave()  # lo que se dibuja en Explicar modelo (SHAP, clases, alcance)
    pasos_vistos = _Clave(frozenset)  # pasos opcionales ya recorridos con estos modelos
    validacion_cruzada = _Clave(dict)  # resultados por nombre de modelo; se dibujan sin recalcular

    # Reporte
    reporte_generado = _Clave(False)
    resultado_reporte = _Clave()
    id_reporte = _Clave()
    error_guardar = _Clave()

    # Predicciones con datos nuevos
    predicciones = _Clave()  # las últimas, con el modelo final; no se guardan en la base

    @property
    def usuario(self):
        """Usuario para la auditoría."""
        return self.usuario_id if self.usuario_id is not None else "sistema"

    @property
    def sesion(self):
        """Sesión para la auditoría."""
        return self.id_sesion if self.id_sesion is not None else "sin_sesion"

    @property
    def modelo_final(self):
        """El que se explica y va al reporte: el elegido o, si no hay, el recomendado."""
        return self.modelo_elegido or self.modelo_recomendado

    def invalidar(self, desde):
        """
        Descarta lo que dejó de valer porque cambió una etapa.

        Args:
            desde (str): 'datos', 'configuracion', 'entrenamiento', 'modelo' o 'explicacion'
        """
        # Recordarlo evita que Entrenar Modelos recupere de la base lo que se acaba de descartar
        if desde in ("datos", "configuracion") and self.resultados_benchmarking:
            self.resultados_descartados = True
        for clave in _DEPENDIENTES[desde]:
            if clave in st.session_state:
                del st.session_state[clave]

    def cargar_dataset(self, df, filename, metodo_carga, momento):
        """Reemplaza el dataset activo. Con df=None lo descarta."""
        self.invalidar("datos")
        self.df = df
        self.filename = filename
        self.metodo_carga = metodo_carga
        self.upload_timestamp = momento

    def confirmar_configuracion(self, tipo_problema, variable_objetivo, predictoras):
        """
        Deja como vigente la configuración elegida. Si es distinta de la anterior, descarta
        los modelos entrenados con aquella.

        Returns:
            bool: True si había resultados y se descartaron
        """
        cambia = self.cambia_la_configuracion(tipo_problema, variable_objetivo, predictoras)
        self.tipo_problema = tipo_problema
        self.variable_objetivo = variable_objetivo
        self.variables_predictoras = predictoras
        if not cambia:
            return False
        habia_resultados = bool(self.resultados_benchmarking)
        self.invalidar("configuracion")
        self.configuracion_confirmada = _firma(tipo_problema, variable_objetivo, predictoras)
        return habia_resultados

    def cambia_la_configuracion(self, tipo_problema, variable_objetivo, predictoras):
        """Si confirmar esto cambiaría la configuración vigente. No modifica nada."""
        return _firma(tipo_problema, variable_objetivo, predictoras) != self.configuracion_confirmada

    def copiar_vigente_al_borrador(self):
        """Para editar a partir de lo confirmado, o para abandonar lo que se estaba editando."""
        self.borrador_tipo = self.tipo_problema
        self.borrador_objetivo = self.variable_objetivo
        self.borrador_predictoras = list(self.variables_predictoras)

    @property
    def hay_cambios_sin_confirmar(self):
        """Solo tiene sentido con una configuración vigente: sin ella no hay nada que contradecir."""
        return self.configuracion_confirmada is not None and self.cambia_la_configuracion(
            self.borrador_tipo, self.borrador_objetivo, self.borrador_predictoras or []
        )

    def registrar_resultados(self, resultados, configuracion):
        """Guarda un entrenamiento nuevo y descarta lo que salía del anterior."""
        self.invalidar("entrenamiento")
        self.resultados_benchmarking = resultados
        self.configuracion_confirmada = _firma(
            configuracion["tipo_problema"],
            configuracion["variable_objetivo"],
            configuracion["variables_predictoras"],
        )
        self.paso_entrenamiento = None  # si no, cada recarga volvería a registrar el entrenamiento
        self.total_entrenamientos += 1
        self.ultimo_entrenamiento = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")

    def registrar_calidad(self, resumen):
        """Guarda el resumen de calidad. Un reporte generado antes salió sin él."""
        self.invalidar("explicacion")  # lo que viene después de explicar es el reporte
        self.calidad_datos = resumen

    def registrar_recomendacion(self, recomendacion):
        """Una recomendación nueva reemplaza a la elección anterior."""
        anterior = _modelo_y_criterio(self.modelo_final)
        self.modelo_recomendado = recomendacion
        self.modelo_elegido = None
        self._descartar_si_cambio(anterior)

    def elegir_modelo(self, eleccion):
        """Args: eleccion (dict) con la misma forma que una recomendación."""
        anterior = _modelo_y_criterio(self.modelo_final)
        self.modelo_elegido = eleccion
        self._descartar_si_cambio(anterior)

    def _descartar_si_cambio(self, anterior):
        modelo, criterio = _modelo_y_criterio(self.modelo_final)
        if modelo != anterior[0]:
            self.invalidar("modelo")
        elif criterio != anterior[1]:
            self.invalidar("explicacion")  # el reporte muestra el criterio

    def marcar_visto(self, paso):
        """Recuerda que se recorrió un paso opcional (Evaluar, Validación cruzada) con estos modelos."""
        self.pasos_vistos = self.pasos_vistos | {paso}

    def primera_vez(self, evento):
        """
        True solo la primera vez que se pide en la sesión. Es para auditar eventos de una
        página, que se redibuja con cada interacción. Se olvida al cerrar sesión.
        """
        return _anotar("eventos_registrados", evento)

    def primera_vez_con_estos_datos(self, evento):
        """Como primera_vez, pero se olvida además al cambiar los datos: lo dicho de ellos ya no vale."""
        return _anotar("eventos_de_datos", evento)

    def guardar_aviso(self, seccion, tipo, mensaje):
        """Deja un mensaje para mostrar después de st.rerun(), que borra lo ya dibujado."""
        st.session_state.setdefault(f"avisos_{seccion}", []).append((tipo, mensaje))

    def tomar_avisos(self, seccion):
        """Devuelve los mensajes pendientes de una sección y los quita."""
        avisos = st.session_state.pop(f"avisos_{seccion}", [])
        if avisos:
            st.session_state.setdefault("avisos_mostrados", {})[seccion] = avisos
        return avisos

    def olvidar_avisos_mostrados(self):
        """Al empezar un dibujo: lo mostrado en el anterior ya se vio."""
        st.session_state.pop("avisos_mostrados", None)

    def reponer_avisos(self):
        """Antes de redibujar sin que el usuario haya hecho nada: lo recién mostrado vuelve a estar pendiente."""
        for seccion, avisos in st.session_state.pop("avisos_mostrados", {}).items():
            for tipo, mensaje in avisos:
                self.guardar_aviso(seccion, tipo, mensaje)


def _anotar(clave, evento):
    """True si el evento no estaba anotado en la clave; lo anota."""
    anotados = st.session_state.setdefault(clave, set())
    if evento in anotados:
        return False
    anotados.add(evento)
    return True


def _modelo_y_criterio(seleccion):
    seleccion = seleccion or {}
    return (seleccion.get("modelo_recomendado") or {}).get("nombre"), seleccion.get("criterio_usado")


def _firma(tipo_problema, variable_objetivo, predictoras):
    return (tipo_problema, variable_objetivo, frozenset(predictoras))


estado = Estado()
