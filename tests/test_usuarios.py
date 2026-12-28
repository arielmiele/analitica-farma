"""
Cambio de contraseña, propio y obligatorio (PEN-19).

La base es SQLite real sobre un archivo temporal (ver conftest) y los datos, sintéticos.
"""
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

import bcrypt
import pytest
from streamlit.testing.v1 import AppTest

from src.database import backend, sqlite_conn, supabase_conn, usuarios_db
from src.database.init_db import init_db
from src.errores import ErrorDeOperacion
from src.services import usuarios

RAIZ = Path(__file__).parent.parent
CORREO = "admin@analitica-farma.com"
ACTUAL = "contrasena-inicial"
NUEVA = "otra-contrasena-larga"


@pytest.fixture
def base(monkeypatch):
    monkeypatch.setattr(backend, "get_backend", lambda: "sqlite")
    init_db(lambda: ACTUAL)


def _coincide(password):
    hash_guardado = usuarios_db.obtener_usuario_por_email(CORREO)["hash_password"]
    return bcrypt.checkpw(password.encode(), hash_guardado.encode())


def _cambiar(actual=ACTUAL, nueva=NUEVA, repetida=None):
    usuarios.cambiar_password(CORREO, actual, nueva, nueva if repetida is None else repetida, "s")


def test_cambiar_la_contrasena_la_guarda_y_quita_la_obligacion(base, auditoria):
    admin = usuarios_db.obtener_usuario_por_email(CORREO)
    usuarios_db.actualizar_password(admin["id"], admin["hash_password"], debe_cambiar=True)

    _cambiar()

    assert _coincide(NUEVA) and not _coincide(ACTUAL)
    assert usuarios_db.obtener_usuario_por_email(CORREO)["debe_cambiar_password"] == 0
    assert [r["accion"] for r in auditoria] == ["CONTRASENA_CAMBIADA"]
    texto = str(auditoria)
    assert NUEVA not in texto and ACTUAL not in texto and "$2b$" not in texto


@pytest.mark.parametrize("cambio, mensaje", [
    ({"nueva": "corta"}, "al menos 12"),
    ({"nueva": "á" * 37}, "demasiado larga"),  # 74 bytes: bcrypt ignora lo que pasa de 72
    ({"nueva": " con-espacio-al-principio"}, "espacios"),
    ({"nueva": ACTUAL}, "distinta"),
    ({"repetida": "no-coincide-con-la-nueva"}, "no coinciden"),
    ({"actual": "no-es-la-actual"}, "actual no es correcta"),
])
def test_una_contrasena_que_no_cumple_no_se_guarda(base, auditoria, cambio, mensaje):
    with pytest.raises(ErrorDeOperacion, match=mensaje):
        _cambiar(**cambio)

    assert _coincide(ACTUAL)
    assert "CONTRASENA_CAMBIADA" not in [r["accion"] for r in auditoria]


def test_una_base_anterior_recibe_la_columna_sin_perder_usuarios(monkeypatch):
    monkeypatch.setattr(backend, "get_backend", lambda: "sqlite")
    with sqlite3.connect(sqlite_conn.DB_PATH) as conn:
        conn.execute("""CREATE TABLE usuarios (id INTEGER PRIMARY KEY AUTOINCREMENT, nombre TEXT NOT NULL,
                        email TEXT UNIQUE NOT NULL, hash_password TEXT NOT NULL, rol TEXT NOT NULL DEFAULT 'usuario',
                        activo INTEGER NOT NULL DEFAULT 1, fecha_creacion TEXT NOT NULL)""")
        conn.execute("INSERT INTO usuarios (nombre, email, hash_password, fecha_creacion) VALUES ('A', 'a@b.com', 'h', 'f')")

    init_db(MagicMock(side_effect=AssertionError("ya hay usuarios")))
    init_db(MagicMock())  # repetirlo no intenta agregarla otra vez

    assert usuarios_db.obtener_usuario_por_email("a@b.com")["debe_cambiar_password"] == 0


def test_supabase_actualiza_columnas_que_existen(monkeypatch):
    from tests.test_datos import _Cliente

    cliente = _Cliente()
    monkeypatch.setattr(backend, "get_backend", lambda: "supabase")
    monkeypatch.setattr(supabase_conn, "get_client", lambda: cliente)

    usuarios_db.actualizar_password(3, "hash", debe_cambiar=False)

    assert cliente.escrituras == [("usuarios", {"hash_password": "hash", "debe_cambiar_password": 0})]


# ── Interfaz ─────────────────────────────────────────────────────────────────

def _app(**claves):
    pagina = AppTest.from_file(str(RAIZ / "app.py"), default_timeout=60)
    pagina.secrets["auth"] = {"model_key": "clave-de-prueba", "admin_password": ACTUAL}
    for clave, valor in {"logged_in": True, "usuario_id": 1, "usuario_nombre": "Administrador",
                         "usuario_rol": "admin", "usuario_email": CORREO, "id_sesion": "s", **claves}.items():
        pagina.session_state[clave] = valor
    pagina.run()
    assert not pagina.exception
    return pagina


def _completar(pagina, actual, nueva):
    for campo, valor in zip(pagina.text_input, (actual, nueva, nueva), strict=True):
        campo.input(valor)
    next(b for b in pagina.button if b.label == "Cambiar contraseña").click().run()
    assert not pagina.exception


def test_con_contrasena_temporal_solo_se_puede_cambiarla_o_salir(base):
    pagina = _app(debe_cambiar_password=True)

    assert sorted(b.label for b in pagina.button) == ["Cambiar contraseña", "Cerrar sesión"]
    assert any("temporal" in w.value for w in pagina.warning)

    _completar(pagina, ACTUAL, NUEVA)

    assert not pagina.session_state["debe_cambiar_password"]
    assert any("Contraseña actualizada" in s.value for s in pagina.success)
    assert _coincide(NUEVA)


def test_un_rechazo_se_muestra_en_la_pagina(base):
    pagina = _app(debe_cambiar_password=True)

    _completar(pagina, ACTUAL, "corta")

    assert any("al menos 12" in e.value for e in pagina.error)
    assert pagina.session_state["debe_cambiar_password"]
