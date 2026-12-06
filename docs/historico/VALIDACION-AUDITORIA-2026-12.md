# Validación de la auditoría de analitica-farma

Repositorio: https://github.com/arielmiele/analitica-farma, commit `63c4aca` (clon superficial, rama `main`).
Fecha: 6 de diciembre de 2026.
Alcance: validación de los hallazgos de severidad **Alta (8)** y **Media (10)** de la auditoría original. Eso suma **18** hallazgos, no 20: los hallazgos 19 y 20 eran de severidad Baja y quedan fuera. Este documento no propone soluciones.

## Método y límites

- Todas las citas de código son textuales del repositorio, con `archivo:línea`.
- Herramientas: `grep`, `sed`, `ast` de Python, `radon`, `vulture`, `ruff`, metadatos públicos de PyPI y una ejecución puntual en una **copia temporal** del repo (hallazgo 1).
- No se ejecutó la aplicación Streamlit completa. Las afirmaciones sobre comportamiento en tiempo de ejecución (caché, concurrencia) se deducen del código y de la semántica documentada de Streamlit, y están marcadas como tales.
- Escala de confianza: **Muy alto** (reproducido o medido sin ambigüedad), **Alto** (evidencia directa en el código, sin ejecución), **Medio** (evidencia parcial o ausencia de evidencia), **Bajo** (inferencia).

## Resumen de resultados

| # | Hallazgo | Sev. original | Confianza | Estado |
|---|---|---|---|---|
| 1 | Auditoría con campos cruzados | Alta | **Muy alto** | Confirmado (reproducido) |
| 2 | Auditoría falla en silencio y es mutable | Alta | **Alto** | Confirmado, con subafirmaciones corregidas |
| 3 | Sin tests ni CI | Alta | **Muy alto** | Confirmado |
| 4 | Lógica de negocio en páginas | Alta | **Alto** | Confirmado para 05/06; corregido para 02/04 |
| 5 | Doble backend duplicado en la capa de datos | Alta | **Muy alto** | Confirmado, con cifras ajustadas |
| 6 | Negocio importa Streamlit | Alta | **Alto** | Confirmado en 2 módulos; 2 más son importaciones opcionales |
| 7 | Modelos serializados con joblib en la base | Alta | **Alto** | Confirmado el mecanismo; explotabilidad no verificada |
| 8 | Autenticación y secretos | Alta | **Alto** | Confirmado, con una subafirmación corregida |
| 9 | Caché con efectos secundarios | Media | **Alto** | Confirmado por código y semántica de Streamlit |
| 10 | Rigor del flujo de ML | Media | **Alto** (hechos) / **Medio** (impacto) | Confirmado, con una subafirmación corregida |
| 11 | Estimadores globales sin clonar | Media | **Alto** | Confirmado y reforzado |
| 12 | Estado de sesión disperso | Media | **Alto** | Confirmado |
| 13 | Módulos gigantes | Media | **Muy alto** (tamaños) / **Alto** (mezcla) | Confirmado |
| 14 | Código muerto | Media | **Alto** | Confirmado, con cifras ajustadas |
| 15 | Duplicación | Media | **Medio** | Parcialmente confirmado; la formulación original era exagerada |
| 16 | Dependencias | Media | **Alto** (no importadas) / **Medio** (innecesarias) | Parcialmente corregido |
| 17 | Manejo de errores que oculta fallas | Media | **Muy alto** (conteos) / **Alto** (consecuencia) | Confirmado, con cifra corregida |
| 18 | Datos dentro del repositorio | Media | **Alto** (hecho) / **Bajo** (sensibilidad) | Hecho confirmado; sensibilidad no verificada |

## Hallazgo adicional descubierto durante la validación

`src/modelos/evaluador.py` abre conexiones SQLite directas, saltándose `src/database/`: `import sqlite3` en la línea 6 y `sqlite3.connect(db_path)` en las líneas 45, 140, 220 y 415. No estaba en la auditoría original.

---

## Hallazgo 1: Auditoría con campos cruzados

**Archivos:** `src/audit/logger.py`, `src/modelos/modelo_serializer.py`, `src/modelos/visualizador.py`, `src/modelos/validacion_cruzada.py`, `src/modelos/recomendador.py`, `src/ui/validacion_cruzada/analisis.py`.

**Evidencia 1: firma de `log_audit`** (`src/audit/logger.py:71-79`):

```
def log_audit(
    usuario,
    accion: str,
    entidad: str,
    id_entidad: str,
    detalles: str,
    id_sesion: Optional[str] = None,
    logger_name: str = "audit",
) -> None:
```

**Evidencia 2: llamada posicional** (`src/modelos/modelo_serializer.py:28-34`):

```
log_audit(
    id_sesion,
    usuario,
    "SERIALIZACION_MODELO_OK",
    "modelo_serializer",
    f"Modelo serializado correctamente ({len(serialized_model)} bytes)"
)
```

**Evidencia 3: ejecución real** (copia temporal del repo, SQLite recién inicializado). Se llamó a `serializar_modelo({"demo": 1}, "SESION-123", "USUARIO-7")` y se leyó la tabla `auditoria`:

```
{'usuario': 'SESION-123', 'accion': 'USUARIO-7',
 'entidad': 'SERIALIZACION_MODELO_OK', 'id_entidad': 'modelo_serializer',
 'detalles': 'Modelo serializado correctamente (40 bytes)', 'id_sesion': None}
```

**Evidencia 4: conteos (AST sobre todo el repo).** 205 llamadas a `log_audit`, 127 solo con keywords y 78 con argumentos posicionales. De las 78, **42 pasan `(id_sesion, usuario, ACCIÓN, módulo, mensaje)`** (5 argumentos, primer argumento literal `id_sesion`). Líneas:
- `visualizador.py`: 112, 122, 203, 220, 244, 254, 334, 351, 373, 383, 466, 476, 539, 549, 620, 638, 648 (17).
- `validacion_cruzada.py`: 26, 39, 52, 64, 105, 123, 165, 181, 201, 265, 325, 349, 400, 409 (14).
- `recomendador.py`: 48, 64, 93, 106, 228, 248 (6).
- `modelo_serializer.py`: 28, 37, 61, 70 (4).
- `ui/validacion_cruzada/analisis.py`: 91 (1).

**Evidencia 5: el camino es código vivo.** `src/modelos/entrenador.py:456` llama a `serializar_modelos_benchmarking(...)`, que invoca `serializar_modelo`, que genera las llamadas con orden incorrecto.

**Por qué llegué a esta conclusión:** con una firma `(usuario, accion, entidad, id_entidad, detalles)` y cinco argumentos posicionales, Python no falla; asigna en orden. La ejecución real muestra el resultado: la sesión queda en la columna `usuario`, el usuario en `accion` y la acción en `entidad`.

**Matiz y corrección:** en la auditoría original dije que las otras 36 llamadas posicionales "requieren revisión". Revisadas: tienen 5 argumentos con el patrón `("sistema" | usuario_id | session.obtener_estado(...), "ACCIÓN", "módulo", id_entidad, mensaje)` y `id_sesion=` por keyword (ejemplo: `src/datos/cargador.py:57-63`). Respetan el orden de la firma.

**Confianza: Muy alto.**

---

## Hallazgo 2: La auditoría falla en silencio y es mutable

**Archivos:** `src/database/auditoria_db.py`, `src/audit/logger.py`, `src/database/init_db.py`, `src/database/schema_supabase.sql`.

**Evidencia 1: excepciones tragadas.**
- `src/database/auditoria_db.py:24-25`: `except Exception:` / `pass  # Auditoría no debe romper el flujo principal`.
- `src/audit/logger.py:39-40`: `except Exception:` / `pass` (dentro de `SQLiteHandler.emit`).
- `src/audit/logger.py:93-94`: `except Exception as e:` / `pass` (dentro de `log_audit`).

**Evidencia 2: timestamps distintos por backend.**
- SQLite: `src/database/auditoria_db.py:39`: `datetime.now().strftime("%Y-%m-%d %H:%M:%S")`, guardado en `fecha TEXT` (`src/database/init_db.py:88`). Es hora local sin zona horaria.
- Supabase: el insert (`auditoria_db.py:53-60`) no envía `fecha`; la tabla define `fecha TIMESTAMPTZ NOT NULL DEFAULT NOW()` (`src/database/schema_supabase.sql:86`).

**Evidencia 3: ausencia de controles de inmutabilidad.** `grep -rniE "trigger|row level|enable rls|policy" src/database` no devuelve resultados. Tampoco hay `UPDATE` ni `DELETE FROM auditoria` en `src`.

**Por qué llegué a esta conclusión:** los tres bloques descartan cualquier error al registrar auditoría. Los dos backends generan la hora de formas distintas. Para "mutable" solo tengo evidencia de ausencia: el repositorio no define triggers, RLS ni políticas.

**Matices y correcciones:**
- Afirmé que `SQLiteHandler` fija el usuario al crearse, "normalmente vacío" (`logger.py:13`, `60`). Es cierto mecánicamente, pero **no tiene efecto práctico**: `setup_logger` se invoca en 5 páginas (`04_Configurar_Datos.py:20`, `03_Analizar_Calidad.py:9`, `01_Cargar_Datos.py:18`, `05_Entrenar_Modelos.py:18`, `00_Logueo.py:12`) y en todo `src` y `pages` hay **0 llamadas** a `logger.info/warning/error/debug`. El handler no se dispara.
- "24 usos de `datetime.now()`" es el total del repo. El único relevante para auditoría es `auditoria_db.py:39`.
- "Tabla mutable" es una inferencia por ausencia. Podrían existir controles configurados directamente en Supabase, fuera del repo.

**Confianza: Alto** (excepciones silenciadas y timestamps divergentes: Muy alto; mutabilidad: Medio).

---

## Hallazgo 3: Sin tests ni CI

**Archivos:** todo el repositorio.

**Evidencia:**
- `find . -iname '*test*' -not -path './.git/*'` no devuelve nada.
- No existen `.github/` (`ls: cannot access '.github'`), `pytest.ini`, `tox.ini`, `pyproject.toml`, `setup.cfg`, `conftest.py` ni `.pre-commit-config.yaml`.
- `git ls-files | grep -iE "workflow|\.github|\.gitlab|azure-pipelines|Jenkinsfile"` no devuelve nada.
- `requirements.txt:128`: `pytest-runner==6.0.1`. Es un helper de setuptools, no `pytest` ni ningún test.

**Por qué llegué a esta conclusión:** busqué por nombre de archivo, por archivos de configuración de test/lint/empaquetado y por definiciones de CI en el índice de git. No hay ninguno.

**Confianza: Muy alto.**

---

## Hallazgo 4: Lógica de negocio dentro de las páginas

**Archivos:** `pages/Machine Learning/06_Evaluar_Modelos.py`, `pages/Machine Learning/05_Entrenar_Modelos.py`, `pages/Machine Learning/08_Recomendar_Modelo.py`.

**Evidencia 1: tamaño y complejidad** (`wc -l`, `radon cc`):
- `06_Evaluar_Modelos.py`: 1.007 líneas; único `def` es `main()` en la línea 40; complejidad **F (97)**.
- `05_Entrenar_Modelos.py`: 735 líneas; `main` (línea 40) **F (66)**; `mostrar_resumen_resultados` (línea 535) C (16).
- `08_Recomendar_Modelo.py`: 497 líneas; `mostrar_recomendacion` (línea 188) **D (28)**.
- Páginas: 3.985 líneas sobre 13.811 totales en 56 archivos `.py` (28,9%).

**Evidencia 2: cómputo dentro de las páginas.**
- `06_Evaluar_Modelos.py:334-335`: `X_test = np.array(resultados_benchmarking['X_test']) if isinstance(...)`; líneas 348, 357: `y_prob = np.zeros((len(y_test), len(np.unique(y_test))))`; líneas 468 y 508: `es_multiclase = len(np.unique(y_test)) > 2`.
- `05_Entrenar_Modelos.py`: preprocesamiento de columnas dentro de la página (`296: X = df_actual.drop(columns=[var_objetivo_fechas])...`, `318`, `326`, `330`: `X_procesado = X_procesado.drop(columns=...)`, `365: X = df_actual.drop(columns=[var_objetivo])`).
- Conteos de `st.` frente a cómputo (`grep -c`): 06 tiene 137 `st.`, 13 `pd./np.`, 13 `plt./sns.`; 05 tiene 101, 7 y 13.

**Por qué llegué a esta conclusión:** una complejidad ciclomática alta por sí sola podría ser solo ramificación de UI. Las páginas 05 y 06 además hacen preprocesamiento de datos y construcción de matrices de probabilidad, que no son renderizado.

**Corrección:** en la auditoría original incluí `02_Validar_Datos` y `04_Configurar_Datos` como páginas con lógica de negocio. Los datos no lo respaldan: ambas tienen **0** usos de `pd.`/`np.`/`plt.` (132 y 114 llamadas `st.`). Son páginas de UI con mucho acceso a `st.session_state` (ver hallazgo 12), no de cómputo. Para 08, el cómputo es mínimo (2 usos de `pd./np.`); su problema medido es el tamaño y la complejidad de una función.

**Confianza: Alto** para 05 y 06; **Bajo** como "lógica de negocio" para 02 y 04.

---

## Hallazgo 5: Doble backend duplicado en la capa de datos

**Archivos:** `src/database/{auditoria,datasets,init,modelos,reportes,sesiones,usuarios}_db.py`, `src/database/backend.py`, `src/database/schema_supabase.sql`.

**Evidencia 1: despacho por `if` en cada módulo** (`grep -c 'get_backend() == "supabase"'`): auditoria 1, datasets 5, init 1, modelos 7, reportes 2, sesiones 3, usuarios 3. Total **22 puntos de despacho**.

**Evidencia 2: implementaciones paralelas.** `grep -hE "^def _[a-z_]+_(sqlite|supabase)\("` devuelve **45** funciones.

**Evidencia 3: esquema duplicado.** Ambos archivos crean las mismas 8 tablas (`usuarios`, `sesiones`, `datasets`, `configuraciones_modelo`, `benchmarking_modelos`, `reportes`, `auditoria`, `historial_ejecuciones`): `src/database/init_db.py:10-106` (tablas en 10, 20, 29, 41, 53, 68, 81 y 91) y `src/database/schema_supabase.sql:7-108` (tablas en 7, 18, 27, 39, 51, 66, 79 y 91). Un diff entre las listas de `CREATE TABLE` no muestra diferencias.

**Evidencia 4: lectura del backend en cada llamada** (`src/database/backend.py:21-27`):

```
import streamlit as st
backend = st.secrets.get("general", {}).get("DB_BACKEND", "")
if backend:
    return backend.lower()
...
return os.getenv("DB_BACKEND", "sqlite").lower()
```

**Evidencia 5: conexiones SQLite por llamada.** `grep -rn "get_connection()" src` da 22 coincidencias; **1 es la definición** (`sqlite_conn.py`), así que son **21 sitios de uso**.

**Evidencia 6: SQLAlchemy y Alembic sin uso en código.** `grep -rniE "sqlalchemy|alembic"` en `.py`, `.ini` y `.toml` no devuelve resultados. Aparecen en `requirements.txt` (hallazgo 16 explica por qué).

**Por qué llegué a esta conclusión:** el patrón "función pública con `if` que delega en `_x_sqlite` o `_x_supabase`" aparece de forma sistemática y está medido con conteos exactos. Los esquemas duplicados coinciden tabla por tabla.

**Corrección de cifras:** "22 conexiones por llamada" debe leerse como **21 sitios de uso** más la definición.

**Confianza: Muy alto.**

---

## Hallazgo 6: La capa de negocio importa Streamlit

**Archivos:** `src/datos/cargador.py`, `src/datos/formateador.py`, `src/database/backend.py`, `src/database/supabase_conn.py`, `src/state/session_manager.py`.

**Evidencia 1: importaciones fuertes a nivel de módulo en la capa `datos`.**
- `src/datos/cargador.py:8`: `import streamlit as st`; uso real en la línea 190: `df = st.session_state.get('df', None)`.
- `src/datos/formateador.py:6`: `import streamlit as st`; uso real en la línea 294: `st.session_state['df'] = df`.

**Evidencia 2: importaciones opcionales (dentro de `try`).**
- `src/database/backend.py:21` y `src/database/supabase_conn.py:26`: `import streamlit as st` dentro de un `try` con `except Exception: pass`, como fuente opcional de secrets. Hay fallback a variables de entorno.

**Evidencia 3: estado acoplado a persistencia.** `src/state/session_manager.py:5`: `from src.database.sesiones_db import crear_sesion as _crear_sesion_db, cerrar_sesion`.

**Evidencia 4: contraste con lo declarado.** `README.md:67-69` describe la HU10 "Validación estricta Model-View" como la separación de la lógica de negocio en `src/modelos/` y la presentación en `src/ui/` y `pages/`.

**Por qué llegué a esta conclusión:** `cargador.py` y `formateador.py` están en la capa de datos y dependen de Streamlit de forma dura. `backend.py` y `supabase_conn.py` lo usan de forma tolerante, lo cual acopla, pero no impide ejecutar fuera de Streamlit.

**Corrección:** la auditoría original trató los cuatro módulos por igual. Solo `cargador.py` y `formateador.py` tienen dependencia fuerte.

**Confianza: Alto.**

---

## Hallazgo 7: Modelos serializados con joblib en la base de datos

**Archivos:** `src/modelos/modelo_serializer.py`, `src/modelos/entrenador.py`, `src/database/modelos_db.py`, `src/database/init_db.py`, `src/database/schema_supabase.sql`, `src/database/supabase_conn.py`.

**Evidencia 1: serialización y carga** (`src/modelos/modelo_serializer.py`): línea 26 `joblib.dump(modelo, buffer, compress=3)`; línea 60 `modelo = joblib.load(buffer)`; el contenido se codifica con `base64`.

**Evidencia 2: el blob va dentro del JSON de resultados.** `src/modelos/entrenador.py:456`: `resultados_serializables = serializar_modelos_benchmarking(resultados_serializables, id_sesion, usuario)`; `src/database/modelos_db.py:93`: `resultados_json = json.dumps(resultados, default=str)`; la columna es `resultados_completos TEXT` (`init_db.py:63`) o `JSONB` (`schema_supabase.sql:61`).

**Evidencia 3: la carga reconstruye modelos desde la base.** `src/modelos/entrenador.py:524` y `696`: `resultados = deserializar_modelos_benchmarking(resultados, ...)`; `modelos_db.py:136` y `151`: `json.loads(row["resultados_completos"])`.

**Evidencia 4: sin integridad ni versionado.** `grep -rniE "sha256|hashlib|__version__" src` no devuelve nada relevante: no hay hash ni versión de scikit-learn.

**Evidencia 5: clave de servicio documentada.** `src/database/supabase_conn.py:7`: `- SUPABASE_KEY (service_role key para acceso sin RLS)`.

**Por qué llegué a esta conclusión:** el flujo "modelo → joblib → base64 → JSON en la base → `joblib.load` al leer" está completo y cada paso tiene su línea. `joblib.load` ejecuta código arbitrario al deserializar objetos manipulados; es una propiedad conocida del formato pickle que usa joblib. Que quien escriba en la tabla pueda ejecutar código depende de quién tenga permisos de escritura, y eso no se puede ver en el repo.

**Limites:** no verifiqué la configuración real de despliegue de Supabase. La clave `service_role` está documentada como requisito, no confirmada como la que se usa en producción.

**Confianza: Alto** (mecanismo: Muy alto; explotabilidad real: Medio).

---

## Hallazgo 8: Autenticación y secretos

**Archivos:** `pages/00_Logueo.py`, `src/database/usuarios_db.py`, `src/seguridad/autenticador.py`, `src/ui/sidebar.py`, `src/state/session_manager.py`.

**Evidencia 1: secreto hardcodeado** (`pages/00_Logueo.py:44-46`):

```
cookie_name="analitica_farma_auth",
cookie_key="analitica_farma_local_secret_key",
cookie_expiry_days=0,
```

**Evidencia 2: credenciales de todos los usuarios activos en cada ejecución del script de login.** `pages/00_Logueo.py:40`: `credentials = cargar_credentials_para_auth()`; la función delega en `_cargar_credentials_sqlite` (`usuarios_db.py:71-73`: `SELECT nombre, email, hash_password FROM usuarios WHERE activo = 1`) o en `_cargar_credentials_supabase` (`usuarios_db.py:118-119`, con `.eq("activo", 1)`).

**Evidencia 3: `rol` se guarda y se muestra, pero no se usa para autorizar.** Todas las referencias fuera de `database/`: `src/ui/sidebar.py:96` (`st.write("**Rol:**", user["usuario_rol"])`), `src/state/session_manager.py:239` y `250` (guardar y leer en sesión), `pages/00_Logueo.py:65` (asignación al iniciar sesión), `src/seguridad/autenticador.py:31`. Ninguna es una comprobación condicional de permisos.

**Evidencia 4: sin secretos versionados aparte del anterior.** `git ls-files | grep -iE "secrets|\.env"` no devuelve nada; `.gitignore:428` ignora `.streamlit/secrets.toml`.

**Por qué llegué a esta conclusión:** el literal `cookie_key` está en código versionado. El `grep` de `rol` recorre todo `src`, `pages` y `app.py`, y no aparece ninguna condición que lo evalúe.

**Corrección:** en la auditoría original dije que había "dos rutas de autenticación". Lo que hay es **una ruta viva** (`streamlit-authenticator` en `00_Logueo.py`) y **una ruta muerta**: `validar_usuario` (`autenticador.py:10-42`) no tiene referencias y `validar_credenciales` solo se usa desde ella (`autenticador.py:16`). No es una segunda ruta activa. Tampoco verifiqué qué efecto tiene `cookie_expiry_days=0` en la versión instalada (0.3.3).

**Confianza: Alto** (secreto hardcodeado y ausencia de autorización por rol: Muy alto; efecto de `cookie_expiry_days=0`: no verificado).

---

## Hallazgo 9: Caché con efectos secundarios

**Archivos:** `pages/Machine Learning/05_Entrenar_Modelos.py`, `src/modelos/entrenador.py`, `src/state/session_manager.py`.

**Evidencia 1: la función cacheada** (`05_Entrenar_Modelos.py:21-38`):

```
@st.cache_data(show_spinner=False, ttl=3600)  # Cache válida por 1 hora
def ejecutar_benchmarking_cached(X, y, tipo_problema, test_size, trigger_key=None):
    ...
    usuario = SessionManager().obtener_estado("usuario_id", "sistema")
    id_sesion = SessionManager().obtener_estado("id_sesion", "sin_sesion")
    return ejecutar_benchmarking(X, y, tipo_problema=tipo_problema, test_size=test_size, usuario=usuario, id_sesion=id_sesion)
```

**Evidencia 2: `trigger_key` no se usa en el cuerpo.** El docstring (línea 31) dice: "Parámetro que al cambiar invalida la caché (para control manual)". Vulture lo marca como variable sin uso con 100% de confianza (`05_Entrenar_Modelos.py:22`). Se invoca con `trigger_key=session.obtener_trigger_benchmarking()` (línea 455), y el contador vive en `session_manager.py:145-178`.

**Evidencia 3: la función cacheada audita por dentro.** `ejecutar_benchmarking` contiene llamadas a `log_audit` en `src/modelos/entrenador.py:289, 336, 355, 366, 405` (aprox.; derivadas del rango 259+).

**Por qué llegué a esta conclusión:** `st.cache_data` devuelve el resultado almacenado sin ejecutar el cuerpo de la función cuando los argumentos coinciden. Por lo tanto, ante un acierto de caché, `log_audit` no se ejecuta. Además, `usuario` e `id_sesion` se leen dentro de la función y no forman parte de la clave de caché.

**Límites:** el comportamiento de la caché lo deduje de la documentación y semántica de Streamlit; no lo ejecuté. El efecto de que dos usuarios con los mismos argumentos compartan un resultado cacheado es una consecuencia deducida, no probada.

**Confianza: Alto.**

---

## Hallazgo 10: Rigor del flujo de ML

**Archivos:** `src/modelos/entrenador.py`, `src/modelos/validacion_cruzada.py`.

**Evidencia 1: división sin estratificar** (`entrenador.py:134-135`):

```
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=42
```

**Evidencia 2: escalado antes de la validación cruzada** (`entrenador.py:139-141`): `scaler = StandardScaler()`, `X_train = scaler.fit_transform(X_train)`, `X_test = scaler.transform(X_test)`. Después, `entrenador.py:219`: `cross_val_score(modelo, X_train, y_train, cv=5, scoring='accuracy')` y `:232`: `cross_val_score(modelo, X_train, y_train, cv=5, scoring='r2')`. El escalador se ajustó sobre todo `X_train` antes de que `cross_val_score` genere sus particiones.

**Evidencia 3: sin `Pipeline`.** `grep -rnE "Pipeline|make_pipeline|ColumnTransformer|clone\(|deepcopy|copy\.copy" src pages` no devuelve nada.

**Evidencia 4: métrica de CV fija en clasificación.** `entrenador.py:219`: `scoring='accuracy'`. En el mismo bloque (líneas 212-215), las métricas del split de test sí incluyen `precision`, `recall` y `f1` con `average='weighted'`.

**Evidencia 5: `random_state=42` repetido.** 20 apariciones en `src`: 14 en `entrenador.py`, 3 en `validacion_cruzada.py`, 2 en `ui/validacion_cruzada/configuracion.py`, 1 en `explicador.py`.

**Por qué llegué a esta conclusión:** el escalador se ajusta a todo el conjunto de entrenamiento y la CV posterior reparte datos ya escalados con estadísticas calculadas sobre todos los pliegues. Es una fuga clásica de preprocesamiento a la validación. Con `StandardScaler` su magnitud suele ser pequeña.

**Corrección:** en la auditoría original dije "no hay estratificación" de forma general. Con `cv=5` y un clasificador, scikit-learn usa `StratifiedKFold` por defecto, así que la CV de `entrenador.py` **sí** está estratificada; además `validacion_cruzada.py:94` usa `StratifiedKFold` explícitamente. La falta de estratificación aplica **solo al `train_test_split`** (líneas 134-135).

**Confianza: Alto** para los hechos; **Medio** sobre el impacto real (no medí el efecto de la fuga ni el desbalance de clases de ningún dataset).

---

## Hallazgo 11: Estimadores globales sin clonar

**Archivos:** `src/modelos/entrenador.py`.

**Evidencia 1: instancias a nivel de módulo** (`entrenador.py:48-57` y `59-70`): `CLASSIFICATION_MODELS = { 'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42), ... 'AdaBoost': AdaBoostClassifier(random_state=42) }` y `REGRESSION_MODELS = { 'LinearRegression': LinearRegression(), 'Ridge': Ridge(random_state=42), ... }`.

**Evidencia 2: se usan sin copiar.** Línea 307: `modelos = CLASSIFICATION_MODELS if tipo_problema == 'clasificacion' else REGRESSION_MODELS`; línea 335: `for nombre, modelo in modelos.items():`; línea 196: `modelo.fit(X_train, y_train)`; línea 199: `resultado['modelo_objeto'] = modelo`.

**Evidencia 3: no hay clonado en todo el repo.** El grep de `clone(|deepcopy|copy.copy` (evidencia 3 del hallazgo 10) no encuentra nada.

**Por qué llegué a esta conclusión:** la misma instancia global se reentrena en cada benchmarking y la referencia a esa instancia se guarda en `resultado['modelo_objeto']`. Cada nueva ejecución sobrescribe el estado ajustado del objeto que quedó en resultados anteriores.

**Corrección:** en la auditoría original dije "(verificar si se clonan)" y llamé a las variables `MODELOS_*`. Verificado: no se clonan, y los nombres reales son `CLASSIFICATION_MODELS` y `REGRESSION_MODELS`. Que el estado compartido cause problemas entre sesiones concurrentes en la práctica es una deducción; no se probó con ejecución.

**Confianza: Alto** (ausencia de clonado: Muy alto; impacto concurrente: Medio).

---

## Hallazgo 12: Estado de sesión disperso

**Archivos:** `src/state/session_manager.py` y todas las páginas.

**Evidencia 1: conteos** (regex sobre `st.session_state[...]`, `.get(...)` y atributo): **38 claves distintas**; en la primera medición con otra regex había salido 39 (la diferencia depende de qué formas de acceso cuenta cada patrón). **210 accesos en `pages/`**: `04_Configurar_Datos.py` 71, `02_Validar_Datos.py` 63, `01_Cargar_Datos.py` 30, `03_Analizar_Calidad.py` 21, `10_Reporte.py` 13, `07_Validacion_Cruzada.py` 6, `09_Explicar_Modelo.py` 4, `00_Logueo.py` 2. `session_manager.py` suma 55 y `app.py` 1.

**Evidencia 2: claves duplicadas con fallback** (`src/state/session_manager.py:50` y `53`): `st.session_state.get('variables_predictoras', st.session_state.get('predictores', []))`. También `session_manager.py:84-85`: `if 'predictores' in st.session_state: del st.session_state.predictores` y `pages/Datos/01_Cargar_Datos.py:109` y `245`: `for key in ["predictores", "target", "variable_objetivo"]:`.

**Evidencia 3: mezcla de responsabilidades.** `session_manager.py` define 17 métodos; mezcla estado (`init_session_state`, línea 14), presentación (`session_manager.py:58`: `info["origen"] = 'Local (SQLite)'`) y persistencia (importa `crear_sesion`/`cerrar_sesion` de `sesiones_db`, línea 5; `logout` en la línea 205 llama a `cerrar_sesion(id_sesion)`).

**Por qué llegué a esta conclusión:** los conteos salen del código; la dualidad `predictores` / `variables_predictoras` aparece con ambos nombres en uso real.

**Límites:** "no encontré linaje de las transformaciones" (flujo de datos) lo afirmé por ausencia al buscar; no revisé exhaustivamente cada página.

**Confianza: Alto.**

---

## Hallazgo 13: Módulos gigantes que mezclan cálculo y gráficos

**Archivos:** `src/modelos/evaluador.py`, `src/modelos/visualizador.py`, `src/ui/validacion_cruzada/visualizacion.py`, `src/modelos/entrenador.py`, `src/reportes/generador.py`.

**Evidencia 1: tamaños y mantenibilidad** (`wc -l`, `radon mi`): `evaluador.py` 1.277 líneas (MI 31,65); `visualizador.py` 898 (MI 35,83); `ui/validacion_cruzada/visualizacion.py` 698 (MI 32,15); `entrenador.py` 725 (MI 49,26); `generador.py` 531 (MI 27,24).

**Evidencia 2: complejidad.** `generador.py:167`: `generar_reporte_completo` **F (61)**.

**Evidencia 3: mezcla de dependencias en `evaluador.py`** (`evaluador.py:6-14`): `import sqlite3`, `import matplotlib.pyplot as plt`, `from matplotlib.figure import Figure`, `from src.audit.logger import log_audit`; 13 líneas con `plt.` o `matplotlib`. Además abre conexiones SQLite directas en las líneas 45, 140, 220 y 415.

**Por qué llegué a esta conclusión:** los tamaños y las métricas son medidas directas. Que el módulo mezcla cálculo, gráficos y acceso a datos lo respaldan sus imports y sus 4 conexiones directas.

**Límites:** el índice de mantenibilidad de radon es una métrica heurística; los valores 27 a 36 se clasifican como "A" por su escala, aunque están entre los más bajos del repo (`generador.py` es el peor).

**Confianza: Muy alto** (tamaños, complejidad); **Alto** (mezcla de responsabilidades).

---

## Hallazgo 14: Código muerto

**Archivos:** ver tabla.

**Método:** `vulture src pages app.py --min-confidence 60`, más una búsqueda propia de cada nombre en todo el repo (`re.search(r'\bnombre\b')` en cada línea de cada `.py`), más un chequeo de uso dinámico (`getattr`, `importlib`, `__import__`, `globals()`, `eval`).

**Evidencia:** 28 funciones o métodos sin ninguna llamada. Sumadas sus líneas (de `def` a `end_lineno`): **1.588 líneas** (11,5% de 13.811).

| Archivo | Funciones sin referencias | Líneas |
|---|---|---|
| `src/modelos/evaluador.py` | `evaluar_modelo_detallado` (16-111), `generar_curvas_aprendizaje` (193-303), `cargar_benchmarking_seleccionado` (390-447), `obtener_modelo_desde_benchmarking` (449-502), `generar_visualizaciones_clasificacion` (503-608), `generar_visualizaciones_regresion` (609-688), `generar_tabla_metricas` (768-817), `calcular_metricas_clasificacion_completas` (968-1026), `comparar_modelos_regresion_completo` (1028-1093), `generar_visualizacion_comparacion_regresion` (1095-1150), `calcular_metricas_modelo_individual` (1229-1277) | 785 de 1.277 |
| `src/datos/` | `analizador.obtener_recomendaciones` (459-563), `formateador.convertir_unidades` (117-205), `formateador.corregir_tipos_datos` (208-281), `limpiador.eliminar_duplicados` (103-190), `limpiador.fusionar_duplicados` (192-297), `transformador.convertir_unidades` (212-363) | resto |
| `src/ui/validacion_cruzada/visualizacion.py` | `mostrar_metricas_validacion` (69-97), `crear_grafico_distribucion_cv` (289-321), `mostrar_comparacion_modelos` (324-356) | resto |
| `src/database/` | `obtener_dataset_por_id` (`datasets_db.py:43-47`), `obtener_reporte_por_id` (`reportes_db.py:36-40`), `obtener_sesion` (`sesiones_db.py:29-33`), `crear_usuario` (`usuarios_db.py:41-49`) | resto |
| Otros | `visualizador.figura_a_base64` (662-676), `autenticador.validar_usuario` (10-42), `SessionManager.reset_analysis` (`session_manager.py:73`), `SessionManager.clear_user` (`session_manager.py:255`) | resto |

**Casos que parecían usarse pero no se llaman:**
- `comparar_modelos_regresion_completo` aparece en `evaluador.py:1100` solo dentro de un docstring ("...generados por comparar_modelos_regresion_completo").
- `convertir_unidades`, `eliminar_duplicados` y `fusionar_duplicados` aparecen en líneas como `accion="convertir_unidades"`; son cadenas de auditoría, no llamadas.
- `obtener_dataset_por_id` está importada en `pages/Datos/01_Cargar_Datos.py:10` pero nunca se llama (vulture la marca como import sin uso, 90%).
- `src/datos/formateador.py`: la única función que usa alguna página es `persistir_dataframe` (`pages/Datos/02_Validar_Datos.py:21`). `formateador.estandarizar_fechas` (11-114) tampoco tiene llamadas externas, aunque vulture no la marcó porque `transformador.py:92` llama a otra función del mismo nombre. No está incluida en las 28 de arriba.

**Correcciones respecto a la auditoría original:** el informe decía 27 funciones y ~1.580 líneas. Revisadas: `footer` (`generador.py:36`) era un falso positivo, porque es un método de la subclase `_PDF(FPDF)` que la librería invoca por su cuenta; se excluye. Se suman dos métodos decorados (`reset_analysis`, `clear_user`) que el cálculo anterior no medía. Resultado: **28 funciones, 1.588 líneas**.

**Por qué llegué a esta conclusión:** sin referencias por nombre en ningún archivo, sin importación dinámica (los únicos `getattr` son sobre atributos de objetos, p. ej. `generador.py:37-38`, `07_Validacion_Cruzada.py:89`) y sin carga de módulos por cadena.

**Límites:** el análisis es estático. Una llamada construida con cadenas o por reflexión no se detectaría; no encontré ninguna.

**Confianza: Alto** (Muy alto para las funciones sin ninguna aparición fuera de su definición).

---

## Hallazgo 15: Duplicación

**Archivos:** `src/datos/transformador.py`, `src/datos/formateador.py`, `src/modelos/configurador.py`, `src/modelos/entrenador.py`, `src/database/modelos_db.py`.

**Evidencia 1: mismas funciones en dos módulos.**
- `src/datos/transformador.py:120` y `src/datos/formateador.py:11`: `def estandarizar_fechas(df, columna, id_sesion, usuario, formato_destino='ISO')`.
- `src/datos/transformador.py:212`: `def convertir_unidades(df, columna, unidad_destino, id_sesion, usuario, unidad_origen=None)` y `src/datos/formateador.py:117`: `def convertir_unidades(df, columna, unidad_destino, id_sesion, usuario)`.

**Evidencia 2: similitud textual medida** (`difflib.SequenceMatcher`): `estandarizar_fechas` 0,16 (90 vs. 104 líneas); `convertir_unidades` 0,28 (152 vs. 89 líneas).

**Evidencia 3: mismos nombres en capas distintas.**
- `configurador.py:11` y `modelos_db.py:63` (`guardar_configuracion_modelo`); `configurador.py:39` y `modelos_db.py:75` (`obtener_configuracion_modelo`).
- `entrenador.py:490` y `modelos_db.py:25` (`obtener_ultimo_benchmarking`); `entrenador.py:503` y `modelos_db.py:32` (`obtener_benchmarking_por_id`).
- Cuerpo de `configurador.obtener_configuracion_modelo` (`configurador.py:39-41`): `"""Obtiene la configuración más reciente desde SQLite."""` / `return _obtener(id_sesion, usuario, id_configuracion, id_usuario)`. En cambio `configurador.guardar_configuracion_modelo` agrega auditoría (`log_audit`, líneas 15-34) y `raise`.

**Por qué llegué a esta conclusión:** hay capacidades implementadas dos veces (fechas y unidades) en `datos`, y funciones con el mismo nombre en dos capas.

**Corrección importante:** en la auditoría original hablé de "duplicación" como si fueran copias. Las medidas muestran que **no son copias** (similitud 0,16 y 0,28): son implementaciones paralelas distintas. Los pares de `configurador`/`entrenador` frente a `modelos_db` son **wrappers con el mismo nombre**: `obtener_configuracion_modelo` y `obtener_ultimo_benchmarking` delegan sin lógica propia; `guardar_configuracion_modelo` y `obtener_benchmarking_por_id` agregan auditoría o deserialización, así que no son un simple pass-through. Además, la copia de `formateador` está en gran parte sin uso (hallazgo 14).

**Confianza: Medio** (existencia de funcionalidad paralela: Alto; que sea "duplicación de código": Bajo).

---

## Hallazgo 16: Dependencias

**Archivos:** `requirements.txt`, `src/datos/cargador.py`.

**Evidencia 1: cantidad.** `requirements.txt` fija **155** paquetes (`grep -E '^[A-Za-z0-9_.-]+=='`). Las líneas 1-28 son un encabezado comentado que incluye nombres de la biblioteca estándar (13 de ellos: `os`, `sys`, `datetime`, `time`, `io`, `typing`, `uuid`, `logging`, `traceback`, `json`, `hashlib`, `sqlite3`, `base64`, `re`).

**Evidencia 2: paquetes sin ninguna importación** (`grep -rnEi "^\s*(import|from)\s+<paquete>"` en `src`, `pages`, `app.py`): mlflow, databricks-sdk, boto3, fastapi, flask, docker, gitpython, mcp, catboost, lightgbm, xgboost, lazypredict, yellowbrick, umap-learn, sqlalchemy, alembic, PyPDF2, reportlab, pdfkit, loguru, statsmodels, imbalanced-learn, missingno, scikit-plot: **24 paquetes** con 0 importaciones.

**Evidencia 3: parte de ellos son dependencias transitivas** (metadatos `requires_dist` de PyPI):
- `mlflow==3.1.1` requiere: alembic, docker, flask, graphene, gunicorn, sqlalchemy, waitress, mlflow-skinny.
- `mlflow-skinny==3.1.1` requiere: databricks-sdk, fastapi, gitpython, uvicorn, entre otros.
- `lazypredict==0.2.16` requiere: lightgbm, xgboost, mlflow, pytest-runner, tqdm.
- `mcp==1.9.4` requiere: httpx-sse, sse-starlette, starlette, uvicorn.
- Con esto se explican **9** de los 24 como transitivas: databricks-sdk, fastapi, flask, docker, gitpython, lightgbm, xgboost, sqlalchemy, alembic. Quedan **15** sin explicación verificada: mlflow, boto3, mcp, catboost, lazypredict, yellowbrick, umap-learn, PyPDF2, reportlab, pdfkit, loguru, statsmodels, imbalanced-learn, missingno, scikit-plot. No consulté si alguno de estos 15 es dependencia de otros paquetes no revisados.

**Evidencia 4: `chardet`.** Se usa en `src/datos/cargador.py:19-22` (`import chardet` dentro de `try`, con `except ImportError` y fallback a `latin-1`) y no figura en `requirements.txt`.

**Por qué llegué a esta conclusión:** comparé las importaciones reales con el archivo de requisitos y luego revisé qué parte se explica por dependencias transitivas.

**Corrección:** la auditoría original decía "al menos 18 paquetes de nivel superior no se importan". La cifra correcta es **24 paquetes sin importar, de los cuales 9 son transitivos de mlflow/lazypredict**. La afirmación de que son "innecesarios" no está demostrada: que estén instalados porque otro paquete los exige es una razón legítima. Tampoco `chardet` es un fallo duro: tiene fallback.

**Confianza: Alto** (que no se importan: Muy alto); **Medio** (que sean prescindibles).

---

## Hallazgo 17: Manejo de errores que oculta fallas

**Archivos:** transversal; ver lista.

**Evidencia 1: conteos.** `grep -rn "except Exception" src pages app.py`: **125** coincidencias. `except:` desnudo: 0. `ruff --select S110,S112`: **14** bloques que tragan la excepción (`pass` o `continue`):
- `pages/Machine Learning/05_Entrenar_Modelos.py:327`
- `src/audit/logger.py:39` y `93`
- `src/database/auditoria_db.py:24`, `backend.py:25`, `supabase_conn.py:30`
- `src/database/datasets_db.py:188` y `245`
- `src/datos/cargador.py:34`, `transformador.py:166` (continue), `validador.py:187` y `275` (continue)
- `src/modelos/entrenador.py:468`
- `src/state/session_manager.py:214`

**Evidencia 2: funciones que devuelven `None` ante error.**
- `src/modelos/modelo_serializer.py:44` y `77`: `return None` tras registrar el error en `except`.
- `src/database/datasets_db.py:73-74` (`except Exception:` / `return None`, al fallar `to_parquet`) y `170-171`.

**Por qué llegué a esta conclusión:** los conteos son directos y verificables. Devolver `None` en lugar de propagar obliga al código que llama a comprobar el valor; no revisé cada llamador.

**Corrección:** en la auditoría original dije "11" bloques que tragan errores (conteo con `grep`). Con `ruff` son **14**.

**Confianza: Muy alto** (conteos); **Alto** (que ocultan fallas en la práctica; no auditó cada llamador).

---

## Hallazgo 18: Datos dentro del repositorio

**Archivos:** `data/datasets/502753d6-2a7b-4a30-8524-6b91e8757901.parquet`, `.gitignore`.

**Evidencia:**
- `git ls-files data` lista `data/datasets/.gitkeep`, `data/datasets/502753d6-2a7b-4a30-8524-6b91e8757901.parquet` y `data/modelos/.gitkeep`.
- Tamaño del archivo: 1.597.592 bytes.
- `git check-ignore -v data/datasets/*.parquet` no devuelve ninguna regla: no está ignorado.
- `.gitignore` solo cubre `*.db` (líneas 420-431, incluida `analitica_farma.db` en la 425) y `.streamlit/secrets.toml` (línea 428). `grep -nE "^data|parquet|datasets" .gitignore` no encuentra nada.

**Por qué llegué a esta conclusión:** el archivo está en el índice de git y ninguna regla de ignore lo cubre. Su nombre es el UUID que genera `datasets_db.py` al guardar un dataset, lo que indica que proviene de un uso real de la aplicación.

**Límites:** **no inspeccioné el contenido** (el entorno no tiene `pyarrow` y preferí no instalarlo para abrir datos que podrían ser confidenciales). No puedo afirmar que sean datos reales de proceso ni que sean sensibles; podría tratarse de un dataset de ejemplo.

**Confianza: Alto** (versionado sin ignore); **Bajo** (que contenga datos confidenciales).

---

## Resumen de correcciones a la auditoría original

1. **H1:** las otras 36 llamadas posicionales respetan el orden de la firma; no requieren revisión.
2. **H2:** `SQLiteHandler` no tiene efecto en la práctica (0 llamadas a `logger.*`); "24 `datetime.now()`" es el total del repo y solo `auditoria_db.py:39` aplica a auditoría; "mutable" es inferencia por ausencia.
3. **H4:** las páginas 02 y 04 son UI y estado, sin cómputo; la lógica de cómputo está en 05 y 06.
4. **H5:** 21 sitios de uso de `get_connection()`, no 22.
5. **H6:** solo `cargador.py` y `formateador.py` importan Streamlit de forma dura; `backend.py` y `supabase_conn.py` lo hacen dentro de `try`.
6. **H8:** hay una sola ruta de autenticación viva; la otra es código muerto.
7. **H10:** la CV de `entrenador.py` sí está estratificada por defecto (clasificador con `cv=5`); la falta de estratificación aplica solo al `train_test_split`.
8. **H11:** los nombres son `CLASSIFICATION_MODELS` y `REGRESSION_MODELS`, y se confirmó la ausencia de clonado.
9. **H14:** 28 funciones, 1.588 líneas; `footer` era un falso positivo; se suman `reset_analysis` y `clear_user`.
10. **H15:** son implementaciones paralelas y wrappers, no copias textuales (similitud 0,16 y 0,28).
11. **H16:** 24 paquetes sin importar, 9 explicados como transitivos; "18 de nivel superior" era una cifra no sustentada.
12. **H17:** 14 bloques que tragan excepciones, no 11.
13. **Adicional:** `evaluador.py` abre conexiones SQLite directas (líneas 45, 140, 220, 415).
