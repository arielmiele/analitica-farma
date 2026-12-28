"""
Inicialización del esquema y datos iniciales.
Soporta SQLite (local) y Supabase (cloud) según DB_BACKEND.
"""
import bcrypt
from typing import Callable
from src.database.backend import elegir
from src.database.sqlite_conn import conexion
from src.database.formatos import ahora_utc

_CREATE_TABLES = """
CREATE TABLE IF NOT EXISTS usuarios (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    nombre          TEXT    NOT NULL,
    email           TEXT    UNIQUE NOT NULL,
    hash_password   TEXT    NOT NULL,
    rol             TEXT    NOT NULL DEFAULT 'usuario',
    activo          INTEGER NOT NULL DEFAULT 1,
    debe_cambiar_password INTEGER NOT NULL DEFAULT 0,
    fecha_creacion  TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS sesiones (
    id_sesion       TEXT    PRIMARY KEY,
    id_usuario      INTEGER NOT NULL,
    fecha_inicio    TEXT    NOT NULL,
    fecha_fin       TEXT,
    estado          TEXT    NOT NULL DEFAULT 'ACTIVA',
    FOREIGN KEY (id_usuario) REFERENCES usuarios(id)
);

CREATE TABLE IF NOT EXISTS datasets (
    id_dataset      TEXT    PRIMARY KEY,
    nombre          TEXT    NOT NULL,
    descripcion     TEXT,
    fecha_creacion  TEXT    NOT NULL,
    id_usuario      INTEGER NOT NULL,
    ruta_archivo    TEXT    NOT NULL,
    filas           INTEGER,
    columnas        INTEGER,
    FOREIGN KEY (id_usuario) REFERENCES usuarios(id)
);

CREATE TABLE IF NOT EXISTS configuraciones_modelo (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    id_usuario              INTEGER NOT NULL,
    id_sesion               TEXT    NOT NULL,
    tipo_problema           TEXT,
    variable_objetivo       TEXT,
    variables_predictoras   TEXT,
    configuracion_completa  TEXT,
    fecha_creacion          TEXT    NOT NULL,
    FOREIGN KEY (id_usuario) REFERENCES usuarios(id)
);

CREATE TABLE IF NOT EXISTS benchmarking_modelos (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    id_usuario          INTEGER NOT NULL,
    id_sesion           TEXT    NOT NULL,
    id_dataset          TEXT,
    tipo_problema       TEXT,
    variable_objetivo   TEXT,
    mejor_modelo        TEXT,
    cant_exitosos       INTEGER,
    cant_fallidos       INTEGER,
    resultados_completos TEXT,
    fecha_ejecucion     TEXT    NOT NULL,
    FOREIGN KEY (id_usuario) REFERENCES usuarios(id)
);

-- Modelo que el usuario eligió para un entrenamiento; vale la última fila
CREATE TABLE IF NOT EXISTS selecciones_modelo (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    id_usuario          INTEGER NOT NULL,
    id_sesion           TEXT    NOT NULL,
    id_benchmarking     INTEGER,
    modelo              TEXT    NOT NULL,
    criterio            TEXT,
    comentarios         TEXT,
    fecha               TEXT    NOT NULL,
    FOREIGN KEY (id_usuario) REFERENCES usuarios(id)
);

CREATE TABLE IF NOT EXISTS reportes (
    id_reporte      TEXT    PRIMARY KEY,
    nombre          TEXT    NOT NULL,
    tipo            TEXT,
    fecha           TEXT    NOT NULL,
    id_usuario      INTEGER,
    id_sesion       TEXT,
    id_benchmarking INTEGER,
    id_dataset      TEXT,
    contenido       TEXT,
    FOREIGN KEY (id_usuario) REFERENCES usuarios(id)
);

CREATE TABLE IF NOT EXISTS auditoria (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    usuario     TEXT,
    accion      TEXT,
    entidad     TEXT,
    id_entidad  TEXT,
    detalles    TEXT,
    fecha       TEXT,
    id_sesion   TEXT
);

-- La auditoría solo admite altas
CREATE TRIGGER IF NOT EXISTS auditoria_sin_update BEFORE UPDATE ON auditoria
BEGIN
    SELECT RAISE(ABORT, 'auditoria solo admite altas: UPDATE no permitido');
END;
CREATE TRIGGER IF NOT EXISTS auditoria_sin_delete BEFORE DELETE ON auditoria
BEGIN
    SELECT RAISE(ABORT, 'auditoria solo admite altas: DELETE no permitido');
END;

CREATE TABLE IF NOT EXISTS historial_ejecuciones (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    id_usuario          INTEGER NOT NULL,
    id_sesion           TEXT    NOT NULL,
    dataset_nombre      TEXT,
    tipo_problema       TEXT,
    variable_objetivo   TEXT,
    modelo_ganador      TEXT,
    metrica_nombre      TEXT,
    metrica_valor       REAL,
    total_modelos       INTEGER,
    modelos_exitosos    INTEGER,
    duracion_segundos   REAL,
    timestamp           TEXT    NOT NULL,
    FOREIGN KEY (id_usuario) REFERENCES usuarios(id)
);
"""


def init_db(obtener_password_admin: Callable[[], str]) -> None:
    """
    Crea las tablas y el usuario admin inicial si no existen.

    obtener_password_admin solo se llama cuando no hay ningún usuario, así que una
    instalación ya iniciada no necesita tener ese secreto configurado.
    """
    elegir(_init_sqlite, _init_supabase)(obtener_password_admin)


def _hash(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def _init_sqlite(obtener_password_admin) -> None:
    """Inicialización SQLite: crea tablas y usuario admin."""
    with conexion() as conn:
        conn.executescript(_CREATE_TABLES)
        _agregar_columnas_nuevas_sqlite(conn)
        _crear_usuario_admin_sqlite(conn, obtener_password_admin)


def _init_supabase(obtener_password_admin) -> None:
    """Inicialización Supabase: verifica conexión y crea usuario admin si tabla vacía."""
    from src.database.supabase_conn import get_client
    client = get_client()
    # Verificar si hay usuarios; si no, crear admin
    result = client.table("usuarios").select("id", count="exact").limit(1).execute()
    if result.count == 0:
        hash_pw = _hash(obtener_password_admin())
        client.table("usuarios").insert({
            "nombre": "Administrador",
            "email": "admin@analitica-farma.com",
            "hash_password": hash_pw,
            "rol": "admin",
            "activo": 1,
        }).execute()


def _agregar_columnas_nuevas_sqlite(conn) -> None:
    """CREATE TABLE IF NOT EXISTS no toca una tabla que ya existe: lo agregado después va aparte."""
    columnas = {fila[1] for fila in conn.execute("PRAGMA table_info(usuarios)")}
    if "debe_cambiar_password" not in columnas:
        conn.execute("ALTER TABLE usuarios ADD COLUMN debe_cambiar_password INTEGER NOT NULL DEFAULT 0")


def _crear_usuario_admin_sqlite(conn, obtener_password_admin) -> None:
    """Crea el usuario administrador inicial si la tabla está vacía."""
    row = conn.execute("SELECT COUNT(*) as cnt FROM usuarios").fetchone()
    if row["cnt"] == 0:
        hash_pw = _hash(obtener_password_admin())
        conn.execute(
            """INSERT INTO usuarios (nombre, email, hash_password, rol, activo, fecha_creacion)
               VALUES (?, ?, ?, ?, ?, ?)""",
            ("Administrador", "admin@analitica-farma.com", hash_pw, "admin", 1,
             ahora_utc()),
        )
