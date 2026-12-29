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


# ── Gestión de usuarios (PEN-20) ─────────────────────────────────────────────

ADMIN = {"id_actor": 1, "id_sesion": "s"}
ANA = "ana@empresa.com"


def _cuenta(email):
    return next(c for c in usuarios_db.listar_usuarios() if c["email"] == email)


@pytest.fixture
def ana(base):
    """Una cuenta común, con su contraseña temporal."""
    temporal = usuarios.crear("Ana", ANA, "usuario", **ADMIN)
    return {"id": _cuenta(ANA)["id"], "temporal": temporal}


def test_crear_una_cuenta_genera_una_contrasena_temporal_que_sirve_para_entrar(base, auditoria):
    temporal = usuarios.crear("  Ana ", " Ana@Empresa.com ", "usuario", **ADMIN)

    cuenta = usuarios_db.obtener_usuario_por_email(ANA)
    assert (cuenta["nombre"], cuenta["rol"], cuenta["activo"], cuenta["debe_cambiar_password"]) == ("Ana", "usuario", 1, 1)
    assert bcrypt.checkpw(temporal.encode(), cuenta["hash_password"].encode())
    assert ANA in usuarios_db.cargar_credentials_para_auth()["usernames"]
    assert len(temporal) >= usuarios.LARGO_MINIMO
    fila, = auditoria
    assert (fila["usuario"], fila["accion"], fila["id_entidad"]) == ("1", "USUARIO_CREADO", str(cuenta["id"]))
    assert temporal not in str(auditoria) and "$2b$" not in str(auditoria)


@pytest.mark.parametrize("cambio, mensaje", [
    ({"nombre": "  "}, "Falta el nombre"),
    ({"email": "sin-arroba"}, "no es válido"),
    ({"email": "ana@empresa.com, otra@empresa.com"}, "no es válido"),
    ({"email": CORREO.upper()}, "Ya hay una cuenta"),
    ({"rol": "superusuario"}, "rol"),
])
def test_un_alta_incorrecta_no_crea_nada(base, cambio, mensaje):
    with pytest.raises(ErrorDeOperacion, match=mensaje):
        usuarios.crear(**{"nombre": "Ana", "email": ANA, "rol": "usuario", **cambio}, **ADMIN)

    assert len(usuarios_db.listar_usuarios()) == 1


def test_desactivar_impide_entrar_y_activar_lo_devuelve(ana, auditoria):
    usuarios.cambiar_activo(ana["id"], False, **ADMIN)
    assert usuarios_db.obtener_usuario_por_email(ANA) is None
    assert ANA not in usuarios_db.cargar_credentials_para_auth()["usernames"]
    assert _cuenta(ANA)["activo"] == 0  # sigue en el listado

    usuarios.cambiar_activo(ana["id"], True, **ADMIN)
    assert usuarios_db.obtener_usuario_por_email(ANA)
    assert [r["accion"] for r in auditoria][1:] == ["USUARIO_DESACTIVADO", "USUARIO_ACTIVADO"]


def test_restablecer_reemplaza_la_contrasena_y_obliga_a_cambiarla(ana, auditoria):
    usuarios.cambiar_password(ANA, ana["temporal"], NUEVA, NUEVA, "s")

    temporal = usuarios.restablecer_password(ana["id"], **ADMIN)

    cuenta = usuarios_db.obtener_usuario_por_email(ANA)
    assert cuenta["debe_cambiar_password"] == 1
    assert bcrypt.checkpw(temporal.encode(), cuenta["hash_password"].encode())
    assert not bcrypt.checkpw(NUEVA.encode(), cuenta["hash_password"].encode())
    assert auditoria[-1]["accion"] == "CONTRASENA_RESTABLECIDA" and temporal not in str(auditoria)


def test_un_admin_nuevo_puede_gestionar_y_deja_de_poder_al_perder_el_rol(ana, auditoria):
    como_ana = {"id_actor": ana["id"], "id_sesion": "s2"}
    usuarios.cambiar_rol(ana["id"], "admin", **ADMIN)
    assert auditoria[-1]["detalles"] == "De usuario a admin."
    usuarios.crear("Beto", "beto@empresa.com", "usuario", **como_ana)

    usuarios.cambiar_rol(ana["id"], "usuario", **ADMIN)

    with pytest.raises(usuarios.SinPermiso):
        usuarios.cambiar_rol(_cuenta("beto@empresa.com")["id"], "admin", **como_ana)
    assert _cuenta("beto@empresa.com")["rol"] == "usuario"


ACCIONES = {
    "crear": lambda _id, **quien: usuarios.crear("Beto", "beto@empresa.com", "admin", **quien),
    "activo": lambda id_usuario, **quien: usuarios.cambiar_activo(id_usuario, False, **quien),
    "rol": lambda id_usuario, **quien: usuarios.cambiar_rol(id_usuario, "admin", **quien),
    "restablecer": lambda id_usuario, **quien: usuarios.restablecer_password(id_usuario, **quien),
}


@pytest.mark.parametrize("accion", ACCIONES)
@pytest.mark.parametrize("quien", ["usuario común", "admin desactivado", "id inexistente"])
def test_solo_un_admin_activo_puede_actuar(ana, auditoria, accion, quien):
    if quien == "admin desactivado":
        usuarios.cambiar_rol(ana["id"], "admin", **ADMIN)
        usuarios.cambiar_activo(ana["id"], False, **ADMIN)
    actor = 99 if quien == "id inexistente" else ana["id"]
    antes = usuarios_db.listar_usuarios()

    with pytest.raises(usuarios.SinPermiso):
        ACCIONES[accion](1, id_actor=actor, id_sesion="s")

    assert usuarios_db.listar_usuarios() == antes
    assert _coincide(ACTUAL)
    assert auditoria[-1]["accion"] == "GESTION_USUARIOS_DENEGADA" and auditoria[-1]["usuario"] == str(actor)


@pytest.mark.parametrize("accion", ["activo", "rol", "restablecer"])
def test_nadie_gestiona_su_propia_cuenta(base, accion):
    antes = usuarios_db.listar_usuarios()

    with pytest.raises(ErrorDeOperacion, match="propia cuenta"):
        ACCIONES[accion](1, **ADMIN)

    assert usuarios_db.listar_usuarios() == antes and _coincide(ACTUAL)


def test_un_fallo_al_guardar_se_informa_y_se_audita(ana, auditoria, monkeypatch):
    monkeypatch.setattr(usuarios_db, "actualizar_rol", MagicMock(side_effect=OSError("disco lleno")))

    with pytest.raises(ErrorDeOperacion, match="No se pudo cambiar el rol: disco lleno"):
        usuarios.cambiar_rol(ana["id"], "admin", **ADMIN)

    assert auditoria[-1]["accion"] == "ERROR_GESTION_USUARIOS"


def test_la_gestion_en_supabase_usa_columnas_que_existen(monkeypatch):
    from tests.test_datos import _Cliente

    cliente = _Cliente()
    cliente.filas = [{"id": 7}]
    monkeypatch.setattr(backend, "get_backend", lambda: "supabase")
    monkeypatch.setattr(supabase_conn, "get_client", lambda: cliente)

    assert usuarios_db.listar_usuarios() == [{"id": 7}]
    assert usuarios_db.crear_usuario("Ana", ANA, "hash", "usuario") == 7
    usuarios_db.actualizar_activo(7, False)
    usuarios_db.actualizar_rol(7, "admin")

    assert cliente.escrituras == [
        ("usuarios", {"nombre": "Ana", "email": ANA, "hash_password": "hash", "rol": "usuario",
                      "activo": 1, "debe_cambiar_password": 1}),
        ("usuarios", {"activo": 0}),
        ("usuarios", {"rol": "admin"}),
    ]


def test_el_listado_no_trae_los_hashes(base):
    assert "hash_password" not in usuarios.listar(1)[0]


PAGINA = "pages/Cuenta/Usuarios.py"


def _boton(pagina, etiqueta):
    return next(b for b in pagina.button if b.label == etiqueta)


def _pagina_usuarios():
    pagina = _app().switch_page(PAGINA).run()
    assert not pagina.exception
    return pagina


def test_la_pagina_solo_existe_para_un_admin(base):
    def opciones(pagina):
        return pagina.sidebar.menu_button(key="cuenta").options

    assert any("Usuarios" in o for o in opciones(_app()))

    comun = _app(usuario_rol="usuario")
    assert not any("Usuarios" in o for o in opciones(comun))
    with pytest.raises(ValueError):
        comun.switch_page(PAGINA)


def test_la_pagina_no_se_fia_del_rol_de_la_sesion(ana):
    # Perdió el rol con la sesión abierta: el menú todavía la muestra
    pagina = _app(usuario_id=ana["id"], usuario_email=ANA).switch_page(PAGINA).run()

    assert any("Solo un administrador activo" in e.value for e in pagina.error)
    assert not pagina.dataframe and not pagina.text_input


def test_el_alta_muestra_la_contrasena_una_sola_vez(base, auditoria):
    pagina = _pagina_usuarios()
    pagina.text_input(key="alta_nombre").input("Ana")
    pagina.text_input(key="alta_email").input(ANA)
    _boton(pagina, "Crear cuenta").click().run()

    assert not pagina.exception
    temporal = pagina.code[0].value
    hash_guardado = usuarios_db.obtener_usuario_por_email(ANA)["hash_password"]
    assert bcrypt.checkpw(temporal.encode(), hash_guardado.encode())
    assert list(pagina.dataframe[0].value["Correo"]) == [CORREO, ANA]
    assert pagina.text_input(key="alta_nombre").value == ""

    pagina.run()
    assert not pagina.code
    assert temporal not in str(pagina.session_state.to_dict())
    assert [r["accion"] for r in auditoria if r["entidad"] == "usuarios"] == ["USUARIO_CREADO"]


def test_un_alta_rechazada_conserva_lo_escrito(base):
    pagina = _pagina_usuarios()
    pagina.text_input(key="alta_nombre").input("Ana")
    pagina.text_input(key="alta_email").input("sin-arroba")
    _boton(pagina, "Crear cuenta").click().run()

    assert any("no es válido" in e.value for e in pagina.error)
    assert pagina.text_input(key="alta_nombre").value == "Ana"


def test_desactivar_pide_confirmacion(ana):
    pagina = _pagina_usuarios()
    pagina.selectbox(key="cuenta_elegida").set_value(ana["id"]).run()

    _boton(pagina, "Desactivar cuenta").click().run()
    assert _cuenta(ANA)["activo"] == 1

    pagina.button(key=f"confirmar_desactivar_{ana['id']}").click().run()
    assert not pagina.exception
    assert _cuenta(ANA)["activo"] == 0
    assert "Activar cuenta" in [b.label for b in pagina.button]


def test_la_propia_cuenta_no_se_ofrece_para_gestionar(ana):
    opciones = _pagina_usuarios().selectbox(key="cuenta_elegida").options

    assert opciones == [f"Ana ({ANA})"]
