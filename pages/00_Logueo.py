import streamlit as st
import sys
import os
import streamlit_authenticator as stauth
from src.audit.logger import log_audit

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.state.secretos import SecretoFaltante, leer_secreto
from src.state.session_manager import SessionManager
from src.database.usuarios_db import cargar_credentials_para_auth, obtener_usuario_por_email
from src.state.estado import estado

USUARIO_ANONIMO = "anonimo"

st.title(":material/lock: Iniciar sesión")
st.markdown("**Bienvenido a Analítica Farma**")
st.info(
    "Esta aplicación está diseñada para ayudar a empresas industriales, especialmente del sector farmacéutico, "
    "a analizar, validar y transformar datos de producción, entrenar y comparar modelos de machine learning, "
    "y generar reportes de manera segura y centralizada.\n\n"
    "Se pueden cargar datos desde archivos CSV, hacer limpieza y transformación, evaluar modelos, "
    "obtener recomendaciones y exportar resultados, todo con trazabilidad y control de acceso."
)

# Redirección automática si ya está logueado
if SessionManager.is_logged_in():
    log_audit(
        usuario=estado.usuario,
        accion="LOGIN_REDIRECT",
        entidad="login",
        id_entidad="",
        detalles="Usuario ya logueado, redirigiendo a carga de datos.",
        id_sesion=estado.id_sesion
    )
    st.switch_page("pages/Datos/01_Cargar_Datos.py")

# ── Configurar streamlit-authenticator ────────────────────────────────────────
try:
    cookie_key = leer_secreto("auth", "cookie_key", "AUTH_COOKIE_KEY")
except SecretoFaltante as e:
    st.error(str(e))
    st.stop()

# La librería pide por adelantado los hashes de todos los usuarios activos; no salen del servidor
credentials = cargar_credentials_para_auth()

authenticator = stauth.Authenticate(
    credentials=credentials,
    cookie_name="analitica_farma_auth",
    cookie_key=cookie_key,
    # 0: no se guarda cookie en el navegador; al recargar se vuelve a pedir la contraseña.
    # Una cookie ya presente se sigue leyendo, por eso cookie_key tiene que ser secreto
    cookie_expiry_days=0,
)

# La librería deja False hasta el próximo intento: se limpia para que un redibujo no cuente otro.
# Así, False después de login() significa que se acaba de enviar el formulario con datos incorrectos
if st.session_state.get("authentication_status") is False:
    st.session_state["authentication_status"] = None

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    st.subheader("Acceso con correo y contraseña", divider="rainbow")
    st.write("Solo usuarios autorizados pueden acceder.")
    authenticator.login(
        location="main",
        fields={"Form name": "Iniciar sesión", "Username": "Correo electrónico", "Password": "Contraseña", "Login": "Ingresar"},
    )

auth_status = st.session_state.get("authentication_status")
username_auth = st.session_state.get("username")

if auth_status is True:
    # Login exitoso via streamlit-authenticator — poblar SessionManager
    user_data = obtener_usuario_por_email(username_auth)
    if user_data:
        st.session_state.pop("login_fallido", None)
        SessionManager.set_user(
            usuario_id=user_data["id"],
            usuario_nombre=user_data["nombre"],
            usuario_rol=user_data["rol"],
            usuario_email=user_data["email"],
            debe_cambiar_password=bool(user_data["debe_cambiar_password"]),
        )
        SessionManager.crear_sesion(str(user_data["id"]))
        log_audit(
            usuario=str(user_data["id"]),
            accion="LOGIN_EXITO",
            entidad="USUARIO",
            id_entidad=str(user_data["id"]),
            detalles="Login exitoso.",
            id_sesion=estado.id_sesion
        )
        st.success("Login exitoso. Redirigiendo...")
        st.rerun()

elif auth_status is False:
    # La librería deja el estado en False solo en el redibujo del intento: el aviso se guarda aparte
    st.session_state["login_fallido"] = True
    log_audit(
        usuario=USUARIO_ANONIMO,
        accion="LOGIN_FALLIDO",
        entidad="login_form",
        id_entidad="",
        detalles="Credenciales incorrectas.",
        id_sesion=estado.id_sesion
    )

elif auth_status is None and estado.primera_vez("LOGIN_PENDIENTE"):
    log_audit(
        usuario=USUARIO_ANONIMO,
        accion="LOGIN_PENDIENTE",
        entidad="login_form",
        id_entidad="",
        detalles="Formulario de login mostrado.",
        id_sesion=estado.id_sesion
    )

if st.session_state.get("login_fallido") and auth_status is not True:
    st.error("Correo o contraseña incorrectos.")
