"""
Los secretos salen de la configuración, nunca del código, y sin ellos la app no sigue.
"""
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import bcrypt
import extra_streamlit_components as stx
import jwt
import pytest
import streamlit as st
import supabase
from streamlit.testing.v1 import AppTest

from src.config import ajustes
from src.database import sqlite_conn, supabase_conn
from src.database.backend import get_backend
from src.database.init_db import init_db
from src.state.secretos import SecretoFaltante, cargar_configuracion, leer_secreto

PAGINA = str(Path(__file__).parent.parent / "pages" / "00_Logueo.py")
CLAVE = "clave-sintetica-de-prueba-de-32-caracteres-o-mas"
ADMIN = "admin@analitica-farma.com"


@pytest.fixture(autouse=True)
def sin_configuracion_local(monkeypatch):
    """Los tests no dependen del secrets.toml de la máquina, que además podría apuntar a Supabase."""
    monkeypatch.setattr(st, "secrets", {})
    monkeypatch.setenv("DB_BACKEND", "sqlite")
    monkeypatch.delenv("AUTH_COOKIE_KEY", raising=False)
    monkeypatch.delenv("AUTH_ADMIN_PASSWORD", raising=False)


def _hash_del_admin():
    conn = sqlite_conn.get_connection()
    try:
        return conn.execute("SELECT hash_password FROM usuarios WHERE email = ?", (ADMIN,)).fetchone()[0]
    finally:
        conn.close()


def _no_deberia_pedirse():
    raise AssertionError("Con usuarios en la base no hace falta la contraseña inicial")


def test_st_secrets_tiene_prioridad_sobre_la_variable_de_entorno(monkeypatch):
    monkeypatch.setenv("AUTH_COOKIE_KEY", "desde-entorno")
    assert leer_secreto("auth", "cookie_key", "AUTH_COOKIE_KEY") == "desde-entorno"

    monkeypatch.setattr(st, "secrets", {"auth": {"cookie_key": "desde-secrets"}})
    assert leer_secreto("auth", "cookie_key", "AUTH_COOKIE_KEY") == "desde-secrets"


def test_un_secreto_ausente_o_vacio_es_un_error_que_dice_que_configurar(monkeypatch):
    monkeypatch.setattr(st, "secrets", {"auth": {"cookie_key": ""}})

    with pytest.raises(SecretoFaltante, match="AUTH_COOKIE_KEY"):
        leer_secreto("auth", "cookie_key", "AUTH_COOKIE_KEY")


def test_la_base_de_datos_recibe_lo_cargado_desde_secrets(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "url-del-entorno")
    monkeypatch.setattr(
        st, "secrets", {"general": {"DB_BACKEND": "Supabase"}, "supabase": {"key": "clave-de-secrets"}}
    )
    assert get_backend() == "sqlite"  # nada se lee de secrets hasta que la app lo carga

    cargar_configuracion()

    assert get_backend() == "supabase"
    assert ajustes.supabase_credenciales() == ("url-del-entorno", "clave-de-secrets")


def test_sin_secrets_toml_la_configuracion_sale_del_entorno(monkeypatch):
    sin_archivo = MagicMock()
    sin_archivo.get.side_effect = FileNotFoundError
    monkeypatch.setattr(st, "secrets", sin_archivo)
    monkeypatch.setenv("DB_BACKEND", "supabase")

    cargar_configuracion()

    assert get_backend() == "supabase"


def test_el_cliente_de_supabase_usa_las_credenciales_configuradas(monkeypatch):
    crear = MagicMock()
    monkeypatch.setattr(supabase, "create_client", crear)
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_KEY", raising=False)

    with pytest.raises(RuntimeError, match="Supabase no configurado"):
        supabase_conn.get_client.__wrapped__()

    ajustes.configurar(supabase_url="url", supabase_key="clave")
    supabase_conn.get_client.__wrapped__()

    crear.assert_called_once_with("url", "clave")


def test_el_admin_inicial_se_crea_con_la_contrasena_configurada():
    init_db(lambda: "contrasena-sintetica")

    assert bcrypt.checkpw(b"contrasena-sintetica", _hash_del_admin().encode())
    init_db(_no_deberia_pedirse)


def test_una_base_sin_usuarios_no_se_inicializa_sin_contrasena():
    with pytest.raises(SecretoFaltante):
        init_db(lambda: leer_secreto("auth", "admin_password", "AUTH_ADMIN_PASSWORD"))


def test_el_login_sin_clave_de_sesion_muestra_el_error_y_no_el_formulario():
    pagina = AppTest.from_file(PAGINA, default_timeout=60).run()

    assert not pagina.exception
    assert "AUTH_COOKIE_KEY" in pagina.error[0].value
    assert not pagina.text_input


@pytest.mark.parametrize(
    "clave_de_la_cookie, entra",
    [(CLAVE, True), ("otra-clave-que-no-es-la-configurada-000000", False)],
    ids=["firmada-con-la-clave", "firmada-con-otra"],
)
def test_solo_una_cookie_firmada_con_la_clave_configurada_inicia_sesion(monkeypatch, clave_de_la_cookie, entra):
    init_db(lambda: "contrasena-sintetica")
    monkeypatch.setenv("AUTH_COOKIE_KEY", CLAVE)
    vence = (datetime.now() + timedelta(hours=1)).timestamp()
    cookie = jwt.encode({"username": ADMIN, "exp_date": vence}, clave_de_la_cookie, algorithm="HS256")
    monkeypatch.setattr(stx.CookieManager, "get", lambda self, *args, **kwargs: cookie)

    pagina = AppTest.from_file(PAGINA, default_timeout=60).run()

    assert ("usuario_id" in pagina.session_state) is entra


def test_la_app_con_base_vacia_y_sin_contrasena_muestra_que_configurar():
    pagina = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"), default_timeout=60).run()

    assert not pagina.exception
    assert "AUTH_ADMIN_PASSWORD" in pagina.error[0].value


def test_sin_model_key_la_app_no_arranca_y_dice_que_configurar(monkeypatch):
    monkeypatch.delenv("AUTH_MODEL_KEY")

    pagina = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"), default_timeout=60).run()

    assert "AUTH_MODEL_KEY" in pagina.error[0].value
