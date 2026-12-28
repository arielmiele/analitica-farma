"""
Operaciones sobre benchmarking, historial y configuraciones de modelos.
Soporta SQLite (local) y Supabase (cloud) según DB_BACKEND.
"""
import json
from typing import Optional, Dict
from src.database.backend import elegir
from src.database.sqlite_conn import conexion
from src.database.formatos import a_json, ahora_utc


_COLUMNAS_RESUMEN = (
    "id, tipo_problema, variable_objetivo, cant_exitosos, cant_fallidos, mejor_modelo, fecha_ejecucion"
)


# ── Benchmarking ──────────────────────────────────────────────────────────────

def insertar_benchmarking_modelos(
    resultados: Dict,
    id_usuario: int,
    id_sesion: str,
    usuario: str,
) -> int:
    """Inserta los resultados del benchmarking. Devuelve el ID generado."""
    return elegir(_insertar_benchmarking_sqlite, _insertar_benchmarking_supabase)(resultados, id_usuario, id_sesion)


def obtener_ultimo_benchmarking(id_usuario: Optional[int] = None) -> Optional[Dict]:
    """Devuelve los resultados del último benchmarking."""
    return elegir(_obtener_ultimo_benchmarking_sqlite, _obtener_ultimo_benchmarking_supabase)(id_usuario)


def obtener_benchmarking_por_id(benchmarking_id: int) -> Optional[Dict]:
    """Devuelve los resultados de un benchmarking específico por su ID."""
    return elegir(_obtener_benchmarking_por_id_sqlite, _obtener_benchmarking_por_id_supabase)(benchmarking_id)


def listar_benchmarkings(limite: int, id_usuario: Optional[int] = None) -> list:
    """Devuelve el resumen de los benchmarkings más recientes, sin sus resultados completos."""
    return elegir(_listar_benchmarkings_sqlite, _listar_benchmarkings_supabase)(limite, id_usuario)


# ── Modelo elegido ────────────────────────────────────────────────────────────

def guardar_seleccion_modelo(
    id_benchmarking: Optional[int],
    modelo: str,
    criterio: str,
    comentarios: str,
    id_usuario: int,
    id_sesion: str,
) -> None:
    """Agrega la elección; las anteriores se conservan."""
    fila = {
        "id_usuario": id_usuario,
        "id_sesion": id_sesion,
        "id_benchmarking": id_benchmarking,
        "modelo": modelo,
        "criterio": criterio,
        "comentarios": comentarios,
    }
    elegir(_guardar_seleccion_sqlite, _guardar_seleccion_supabase)(fila)


def obtener_ultima_seleccion(id_benchmarking: int, id_usuario: int) -> Optional[Dict]:
    """Devuelve {'modelo', 'criterio'} de la última elección para ese benchmarking."""
    return elegir(_ultima_seleccion_sqlite, _ultima_seleccion_supabase)(id_benchmarking, id_usuario)


# ── Historial de ejecuciones ──────────────────────────────────────────────────

def insertar_historial_ejecucion(
    resultados: Dict,
    id_usuario: int,
    id_sesion: str,
    dataset_nombre: str = "",
    duracion_segundos: float = 0.0,
) -> int:
    """Inserta un registro en historial_ejecuciones."""
    return elegir(_insertar_historial_sqlite, _insertar_historial_supabase)(resultados, id_usuario, id_sesion, dataset_nombre, duracion_segundos)


def obtener_historial_ejecuciones(id_usuario: Optional[int] = None, limit: int = 50) -> list:
    """Devuelve el historial de ejecuciones para el dashboard de auditoría."""
    return elegir(_obtener_historial_sqlite, _obtener_historial_supabase)(id_usuario, limit)


# ── Configuraciones de modelo ─────────────────────────────────────────────────

def guardar_configuracion_modelo(
    configuracion: Dict,
    id_usuario: int,
    id_sesion: str,
    usuario: str,
) -> int:
    """Guarda la configuración del modelo y devuelve el ID generado."""
    return elegir(_guardar_config_sqlite, _guardar_config_supabase)(configuracion, id_usuario, id_sesion)


# ══════════════════════════════════════════════════════════════════════════════
# IMPLEMENTACIÓN SQLITE
# ══════════════════════════════════════════════════════════════════════════════

def _insertar_benchmarking_sqlite(resultados, id_usuario, id_sesion) -> int:
    resultados_json = json.dumps(resultados, default=str)
    mejor_modelo = ""
    if resultados.get("mejor_modelo"):
        mejor_modelo = resultados["mejor_modelo"].get("nombre", "")

    with conexion() as conn:
        cursor = conn.execute(
            """INSERT INTO benchmarking_modelos
               (id_usuario, id_sesion, id_dataset, tipo_problema, variable_objetivo,
                mejor_modelo, cant_exitosos, cant_fallidos, resultados_completos, fecha_ejecucion)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                id_usuario, id_sesion, resultados.get("id_dataset"),
                resultados.get("tipo_problema", ""),
                resultados.get("variable_objetivo", ""),
                mejor_modelo,
                len(resultados.get("modelos_exitosos", [])),
                len(resultados.get("modelos_fallidos", [])),
                resultados_json,
                ahora_utc(),
            ),
        )
        return cursor.lastrowid


def _obtener_ultimo_benchmarking_sqlite(id_usuario) -> Optional[Dict]:
    filtro, parametros = ("WHERE id_usuario = ?", (id_usuario,)) if id_usuario else ("", ())
    with conexion() as conn:
        row = conn.execute(
            f"SELECT id, resultados_completos FROM benchmarking_modelos {filtro} "
            "ORDER BY fecha_ejecucion DESC, id DESC LIMIT 1",
            parametros,
        ).fetchone()
    if row and row["resultados_completos"]:
        # El id no está dentro del JSON: se conoce recién al insertar
        return {**json.loads(row["resultados_completos"]), "id": row["id"]}
    return None


def _obtener_benchmarking_por_id_sqlite(benchmarking_id) -> Optional[Dict]:
    with conexion() as conn:
        row = conn.execute(
            "SELECT resultados_completos FROM benchmarking_modelos WHERE id = ?",
            (benchmarking_id,),
        ).fetchone()
        if row and row["resultados_completos"]:
            return {**json.loads(row["resultados_completos"]), "id": benchmarking_id}
        return None


def _listar_benchmarkings_sqlite(limite, id_usuario) -> list:
    filtro, parametros = ("WHERE id_usuario = ?", [id_usuario]) if id_usuario else ("", [])
    with conexion() as conn:
        rows = conn.execute(
            f"SELECT {_COLUMNAS_RESUMEN} FROM benchmarking_modelos {filtro} "
            "ORDER BY fecha_ejecucion DESC LIMIT ?",
            [*parametros, limite],
        ).fetchall()
    return [dict(r) for r in rows]


def _extraer_metrica_principal(resultados: Dict):
    """Extrae nombre y valor de la métrica principal del mejor modelo."""
    mejor = resultados.get("mejor_modelo") or {}
    metricas = mejor.get("metricas", {})
    tipo = resultados.get("tipo_problema", "")
    if tipo == "clasificacion":
        return "accuracy", metricas.get("accuracy")
    elif tipo == "regresion":
        return "r2", metricas.get("r2")
    return "", None


def _insertar_historial_sqlite(resultados, id_usuario, id_sesion, dataset_nombre, duracion_segundos) -> int:
    mejor = resultados.get("mejor_modelo") or {}
    metrica_nombre, metrica_valor = _extraer_metrica_principal(resultados)

    with conexion() as conn:
        cursor = conn.execute(
            """INSERT INTO historial_ejecuciones
               (id_usuario, id_sesion, dataset_nombre, tipo_problema, variable_objetivo,
                modelo_ganador, metrica_nombre, metrica_valor, total_modelos,
                modelos_exitosos, duracion_segundos, timestamp)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                id_usuario, id_sesion, dataset_nombre,
                resultados.get("tipo_problema", ""),
                resultados.get("variable_objetivo", ""),
                mejor.get("nombre", ""),
                metrica_nombre, metrica_valor,
                resultados.get("total_modelos", 0),
                len(resultados.get("modelos_exitosos", [])),
                duracion_segundos,
                ahora_utc(),
            ),
        )
        return cursor.lastrowid


def _obtener_historial_sqlite(id_usuario, limit) -> list:
    with conexion() as conn:
        if id_usuario:
            rows = conn.execute(
                """SELECT id, dataset_nombre, tipo_problema, variable_objetivo, modelo_ganador,
                          metrica_nombre, metrica_valor, modelos_exitosos, total_modelos,
                          duracion_segundos, timestamp
                   FROM historial_ejecuciones
                   WHERE id_usuario = ?
                   ORDER BY timestamp DESC LIMIT ?""",
                (id_usuario, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """SELECT id, dataset_nombre, tipo_problema, variable_objetivo, modelo_ganador,
                          metrica_nombre, metrica_valor, modelos_exitosos, total_modelos,
                          duracion_segundos, timestamp
                   FROM historial_ejecuciones
                   ORDER BY timestamp DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]


def _guardar_seleccion_sqlite(fila) -> None:
    with conexion() as conn:
        conn.execute(
            """INSERT INTO selecciones_modelo
               (id_usuario, id_sesion, id_benchmarking, modelo, criterio, comentarios, fecha)
               VALUES (:id_usuario, :id_sesion, :id_benchmarking, :modelo, :criterio, :comentarios, :fecha)""",
            {**fila, "fecha": ahora_utc()},
        )


def _ultima_seleccion_sqlite(id_benchmarking, id_usuario) -> Optional[Dict]:
    with conexion() as conn:
        row = conn.execute(
            "SELECT modelo, criterio FROM selecciones_modelo "
            "WHERE id_benchmarking = ? AND id_usuario = ? ORDER BY id DESC LIMIT 1",
            (id_benchmarking, id_usuario),
        ).fetchone()
    return dict(row) if row else None


def _guardar_config_sqlite(configuracion, id_usuario, id_sesion) -> int:
    with conexion() as conn:
        cursor = conn.execute(
            """INSERT INTO configuraciones_modelo
               (id_usuario, id_sesion, tipo_problema, variable_objetivo,
                variables_predictoras, configuracion_completa, fecha_creacion)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                id_usuario, id_sesion,
                str(configuracion.get("tipo_problema", "")),
                str(configuracion.get("variable_objetivo", "")),
                json.dumps(configuracion.get("variables_predictoras", [])),
                json.dumps(configuracion),
                ahora_utc(),
            ),
        )
        return cursor.lastrowid


# ══════════════════════════════════════════════════════════════════════════════
# IMPLEMENTACIÓN SUPABASE
# ══════════════════════════════════════════════════════════════════════════════

def _insertar_benchmarking_supabase(resultados, id_usuario, id_sesion) -> int:
    from src.database.supabase_conn import get_client
    client = get_client()
    mejor_modelo = ""
    if resultados.get("mejor_modelo"):
        mejor_modelo = resultados["mejor_modelo"].get("nombre", "")

    # select("id"): sin él, Supabase devuelve la fila entera, con todos los modelos
    result = client.table("benchmarking_modelos").insert({
        "id_usuario": id_usuario,
        "id_sesion": id_sesion,
        "id_dataset": resultados.get("id_dataset"),
        "tipo_problema": resultados.get("tipo_problema", ""),
        "variable_objetivo": resultados.get("variable_objetivo", ""),
        "mejor_modelo": mejor_modelo,
        "cant_exitosos": len(resultados.get("modelos_exitosos", [])),
        "cant_fallidos": len(resultados.get("modelos_fallidos", [])),
        "resultados_completos": a_json(resultados),
    }).select("id").execute()
    if result.data:
        return result.data[0].get("id", 0)
    return 0


def _obtener_ultimo_benchmarking_supabase(id_usuario) -> Optional[Dict]:
    from src.database.supabase_conn import get_client
    client = get_client()
    query = client.table("benchmarking_modelos") \
        .select("id, resultados_completos") \
        .order("fecha_ejecucion", desc=True).limit(1)
    if id_usuario:
        query = query.eq("id_usuario", id_usuario)
    result = query.execute()
    if result.data and result.data[0].get("resultados_completos"):
        data = result.data[0]["resultados_completos"]
        data = data if isinstance(data, dict) else json.loads(data)
        return {**data, "id": result.data[0]["id"]}
    return None


def _obtener_benchmarking_por_id_supabase(benchmarking_id) -> Optional[Dict]:
    from src.database.supabase_conn import get_client
    client = get_client()
    result = client.table("benchmarking_modelos") \
        .select("resultados_completos").eq("id", benchmarking_id).limit(1).execute()
    if result.data and result.data[0].get("resultados_completos"):
        data = result.data[0]["resultados_completos"]
        data = data if isinstance(data, dict) else json.loads(data)
        return {**data, "id": benchmarking_id}
    return None


def _listar_benchmarkings_supabase(limite, id_usuario) -> list:
    from src.database.supabase_conn import get_client
    query = get_client().table("benchmarking_modelos") \
        .select(_COLUMNAS_RESUMEN) \
        .order("fecha_ejecucion", desc=True).limit(limite)
    if id_usuario:
        query = query.eq("id_usuario", id_usuario)
    return query.execute().data or []


def _insertar_historial_supabase(resultados, id_usuario, id_sesion, dataset_nombre, duracion_segundos) -> int:
    from src.database.supabase_conn import get_client
    client = get_client()
    mejor = resultados.get("mejor_modelo") or {}
    metrica_nombre, metrica_valor = _extraer_metrica_principal(resultados)

    result = client.table("historial_ejecuciones").insert({
        "id_usuario": id_usuario,
        "id_sesion": id_sesion,
        "dataset_nombre": dataset_nombre,
        "tipo_problema": resultados.get("tipo_problema", ""),
        "variable_objetivo": resultados.get("variable_objetivo", ""),
        "modelo_ganador": mejor.get("nombre", ""),
        "metrica_nombre": metrica_nombre,
        "metrica_valor": metrica_valor,
        "total_modelos": resultados.get("total_modelos", 0),
        "modelos_exitosos": len(resultados.get("modelos_exitosos", [])),
        "duracion_segundos": duracion_segundos,
    }).execute()
    if result.data:
        return result.data[0].get("id", 0)
    return 0


def _obtener_historial_supabase(id_usuario, limit) -> list:
    from src.database.supabase_conn import get_client
    client = get_client()
    query = client.table("historial_ejecuciones") \
        .select("id, dataset_nombre, tipo_problema, variable_objetivo, modelo_ganador, "
                "metrica_nombre, metrica_valor, modelos_exitosos, total_modelos, "
                "duracion_segundos, timestamp") \
        .order("timestamp", desc=True).limit(limit)
    if id_usuario:
        query = query.eq("id_usuario", id_usuario)
    result = query.execute()
    return result.data if result.data else []


def _guardar_config_supabase(configuracion, id_usuario, id_sesion) -> int:
    from src.database.supabase_conn import get_client
    client = get_client()
    result = client.table("configuraciones_modelo").insert({
        "id_usuario": id_usuario,
        "id_sesion": id_sesion,
        "tipo_problema": str(configuracion.get("tipo_problema", "")),
        "variable_objetivo": str(configuracion.get("variable_objetivo", "")),
        "variables_predictoras": a_json(configuracion.get("variables_predictoras", [])),
        "configuracion_completa": a_json(configuracion),
    }).execute()
    if result.data:
        return result.data[0].get("id", 0)
    return 0


def _guardar_seleccion_supabase(fila) -> None:
    from src.database.supabase_conn import get_client
    get_client().table("selecciones_modelo").insert(fila).execute()


def _ultima_seleccion_supabase(id_benchmarking, id_usuario) -> Optional[Dict]:
    from src.database.supabase_conn import get_client
    result = get_client().table("selecciones_modelo") \
        .select("modelo, criterio") \
        .eq("id_benchmarking", id_benchmarking).eq("id_usuario", id_usuario) \
        .order("id", desc=True).limit(1).execute()
    return result.data[0] if result.data else None
