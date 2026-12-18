import streamlit as st
from src.audit.logger import log_audit
from src.database.sesiones_db import crear_sesion as _crear_sesion_db, cerrar_sesion

class SessionManager:
    """
    Autenticación y ciclo de la sesión de Streamlit.
    Las claves de negocio se definen en src/state/estado.py.
    """
    
    @staticmethod
    def init_session_state():
        """Inicializa todas las variables de estado necesarias si no existen"""
        if "logged_in" not in st.session_state:
            st.session_state.logged_in = False
    
    @staticmethod
    def is_logged_in() -> bool:
        """
        Verifica si el usuario está logueado
        
        Returns:
            bool: True si está logueado, False en caso contrario
        """
        return st.session_state.get("logged_in", False)
    
    @staticmethod
    def logout() -> None:
        """
        Cierra la sesión del usuario actual, actualiza el estado en SQLite y limpia session_state.
        No borra la cookie de streamlit-authenticator: con cookie_expiry_days=0 no se escribe ninguna.
        """
        id_sesion = st.session_state.get("id_sesion", None)
        if id_sesion:
            try:
                cerrar_sesion(id_sesion)
            except Exception as e:
                # Cerrar la sesión en la base es secundario: el usuario tiene que poder salir igual
                log_audit(
                    usuario=st.session_state.get("usuario_id", "sistema"),
                    accion="ERROR_CERRAR_SESION",
                    entidad="session_manager",
                    id_entidad=id_sesion,
                    detalles=f"No se registró el fin de la sesión: {e}",
                    id_sesion=id_sesion
                )

        # Se borra todo: quien entre después en la misma pestaña no debe ver datos ni modelos ajenos
        for key in list(st.session_state.keys()):
            del st.session_state[key]

        st.session_state.logged_in = False
    
    @staticmethod
    def set_user(usuario_id: int, usuario_nombre: str, usuario_rol: str, usuario_email: str):
        """
        Guarda los datos mínimos del usuario en la sesión.
        """
        st.session_state.logged_in = True
        st.session_state.usuario_id = usuario_id
        st.session_state.usuario_nombre = usuario_nombre
        st.session_state.usuario_rol = usuario_rol
        st.session_state.usuario_email = usuario_email

    @staticmethod
    def get_user_info() -> dict:
        """
        Devuelve los datos persistentes del usuario en sesión.
        """
        return {
            "usuario_id": st.session_state.get("usuario_id", None),
            "usuario_nombre": st.session_state.get("usuario_nombre", None),
            "usuario_rol": st.session_state.get("usuario_rol", None),
            "usuario_email": st.session_state.get("usuario_email", None),
        }

    @staticmethod
    def crear_sesion(usuario_id: str) -> str:
        """
        Genera un ID de sesión único, lo registra en SQLite y lo almacena en st.session_state.
        """
        if "id_sesion" not in st.session_state:
            id_sesion = _crear_sesion_db(int(usuario_id))
            st.session_state["id_sesion"] = id_sesion
        return st.session_state["id_sesion"]
