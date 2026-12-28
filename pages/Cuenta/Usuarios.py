import streamlit as st

from src.errores import ErrorDeOperacion
from src.services import usuarios
from src.state.estado import estado
from src.ui import usuarios as vista
from src.ui.avisos import mostrar_avisos

st.title(":material/group: Usuarios")
mostrar_avisos(vista.SECCION)
vista.mostrar_password_temporal()

try:
    cuentas = usuarios.listar(estado.usuario_id)
except ErrorDeOperacion as e:
    st.error(str(e))
    st.stop()

vista.tabla(cuentas)
vista.formulario_de_alta()
vista.gestionar([c for c in cuentas if c["id"] != estado.usuario_id])
