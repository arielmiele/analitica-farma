# Auditoría de arquitectura: analitica-farma

Repositorio: https://github.com/arielmiele/analitica-farma (rama `main`)
Fecha del análisis: 6 de diciembre de 2026

## Alcance y límites

- Análisis **estático**: no se ejecutó la aplicación y no existen tests que correr.
- El clon fue superficial (`--depth 1`): no se analizó el historial de commits.
- Herramientas usadas: lectura de código, `radon` (complejidad y mantenibilidad), `vulture` (código muerto), `ruff` (lint) y scripts de AST propios.
- Los hallazgos marcados "(verificar)" son candidatos, no certezas.
- Este documento no incluye código ni cambios propuestos a nivel de implementación.

## Resumen ejecutivo

El proyecto está más ordenado que una app Streamlit típica: tiene carpetas por dominio, bcrypt, navegación protegida con `st.navigation` y esquema SQL versionado. No hace falta reescribirlo. Tiene tres problemas serios:

1. La auditoría, promesa central de una app farmacéutica, tiene un bug de orden de argumentos y falla en silencio.
2. No hay ningún test ni CI.
3. Cerca del 30% del código vive en las páginas de Streamlit.

## Radiografía medida

- 56 archivos `.py`, unas 13.800 líneas.
- Las páginas suman 3.985 líneas (29%).
- Complejidad ciclomática promedio de 5,9 (B) sobre 230 bloques. 30 bloques están en C o peor, 3 de ellos en F: `06_Evaluar_Modelos.main` (97), `05_Entrenar_Modelos.main` (66) y `generar_reporte_completo` (61).
- Cero tests y cero CI.
- 27 funciones sin referencias (vulture) suman unas 1.580 líneas (~11%). Es un piso, porque no cuenta las funciones llamadas solo por código muerto.
- `requirements.txt` tiene 155 paquetes pineados; al menos 18 de nivel superior no se importan.
- Ruff (reglas F, E722, B, S): 28 hallazgos.

---

## A. Los 20 problemas, ordenados por importancia

### 1. Auditoría con campos cruzados
- **Severidad:** Alta
- **Módulos:** `audit/logger.py`, `modelo_serializer`, `visualizador`, `validacion_cruzada`, `evaluador`, `cargador` y otros.
- **Por qué es un problema:** la firma es `log_audit(usuario, accion, entidad, id_entidad, detalles, …)`, pero 78 llamadas son posicionales. En 42 se pasa `(id_sesion, usuario, "ACCION", "modulo", "mensaje")`, así que el registro guarda la sesión como usuario y la acción como entidad.
- **Impacto futuro:** la trazabilidad queda inutilizable para una revisión GxP o Part 11. Las otras 36 llamadas posicionales también requieren revisión.
- **Solución propuesta:** hacer la firma keyword-only para que cada llamada incorrecta falle de inmediato; corregir las llamadas con un codemod y agregar un test.

### 2. La auditoría falla en silencio y es mutable
- **Severidad:** Alta
- **Módulos:** `auditoria_db`, `logger`.
- **Por qué:** `registrar_auditoria` y `log_audit` tragan toda excepción. Los timestamps son locales sin zona horaria (24 usos de `datetime.now()`) y SQLite y Supabase los generan de forma distinta. `SQLiteHandler` fija el usuario al crearse, normalmente vacío. La tabla es editable.
- **Impacto:** se pierden eventos sin aviso y no se puede probar integridad.
- **Solución:** un único punto de auditoría con fallback visible (stderr o archivo), UTC en todos lados, tabla append-only (permisos, triggers o RLS en Supabase) y, opcionalmente, hash encadenado.

### 3. Cero tests y cero CI
- **Severidad:** Alta
- **Módulos:** todo el repositorio.
- **Impacto:** cualquier refactor, incluido este roadmap, se hace a ciegas.
- **Solución:** `pyproject.toml` con ruff y pytest, y CI en GitHub Actions. Empezar con tests de caracterización sobre `src/datos/*` y `entrenador` (funciones sobre DataFrames, fáciles de testear) y luego sumar los repositorios.

### 4. Lógica de negocio dentro de las páginas
- **Severidad:** Alta
- **Módulos:** `05_Entrenar_Modelos`, `06_Evaluar_Modelos`, `08_Recomendar_Modelo`, `02_Validar_Datos`, `04_Configurar_Datos`.
- **Por qué:** `06_Evaluar_Modelos.py` tiene 1.007 líneas y un único `main()` de complejidad 97. En `08`, `mostrar_recomendacion` está en D (28).
- **Impacto:** imposible de testear; cualquier cambio de UI toca la lógica.
- **Solución:** extraer una capa `services/` (casos de uso) y dejar las páginas en 150 líneas o menos, solo renderizado. Hacerlo página por página, empezando por 06.

### 5. Persistencia con doble backend resuelto con `if` en cada función
- **Severidad:** Alta
- **Módulos:** `src/database/*` (7 módulos).
- **Por qué:** cada operación está escrita dos veces (variante SQLite y variante Supabase) con `get_backend()` de por medio. El esquema está duplicado entre `init_db.py` y `schema_supabase.sql`. Se abre una conexión SQLite por llamada (22 sitios). `sqlalchemy` y `alembic` están instalados pero no se usan.
- **Impacto:** cada columna nueva se toca en cuatro lugares y los backends van a divergir.
- **Solución:** un repositorio por entidad con una interfaz y una factory única; o SQLAlchemy Core con migraciones Alembic, que sirve para ambos motores y puede eliminar cerca de la mitad de `database/`.

### 6. La capa de negocio importa Streamlit
- **Severidad:** Alta
- **Módulos:** `datos/cargador.py`, `datos/formateador.py`, `database/backend.py`, `database/supabase_conn.py`; además `state/session_manager.py` importa `sesiones_db`.
- **Impacto:** el núcleo no se puede testear ni reutilizar fuera de Streamlit. Contradice la HU10 del README ("validación estricta Model-View").
- **Solución:** un `config.py` que lea variables de entorno o secrets una sola vez y se inyecte. `import streamlit` solo debe existir en la capa `ui`.

### 7. Modelos guardados como joblib en base64 dentro de JSON
- **Severidad:** Alta
- **Módulos:** `modelo_serializer`, `modelos_db`, `entrenador`.
- **Por qué:** `joblib.load` ejecuta código arbitrario y la app usa la `service_role` key de Supabase. No hay hash de integridad ni versión de scikit-learn guardada.
- **Impacto:** riesgo de seguridad y de reproducibilidad; filas enormes en la base.
- **Solución:** artefactos en archivo o bucket, con SHA-256 y metadatos (versión de sklearn, dataset, parámetros) en la tabla. Verificar el hash antes de cargar.

### 8. Autenticación y secretos
- **Severidad:** Alta
- **Módulos:** `pages/00_Logueo.py`, `usuarios_db`, `seguridad/autenticador.py`.
- **Por qué:**
  - El `cookie_key` está hardcodeado en el código.
  - `cookie_expiry_days` es 0.
  - Hay dos rutas de autenticación; `validar_usuario` queda sin uso.
  - Se cargan todos los hashes en cada render del login.
  - `rol` se guarda, pero hay que verificar si se aplica autorización por rol.
- **Solución:** secreto fuera del código, una sola ruta de auth, autorización explícita por rol y una key de Supabase con permisos mínimos.

### 9. Caché con efectos secundarios
- **Severidad:** Media
- **Módulos:** `05_Entrenar_Modelos.py`.
- **Por qué:** `ejecutar_benchmarking_cached` usa `st.cache_data` (que hashea DataFrames y copia por pickle los resultados con modelos) y adentro audita y lee la sesión. En un cache hit no queda auditoría. El parámetro `trigger_key` es un hack para invalidar.
- **Solución:** entrenar fuera de la caché y guardar los resultados por id de benchmarking. Reservar `cache_data` para lecturas puras.

### 10. Rigor del flujo de ML
- **Severidad:** Media
- **Módulos:** `entrenador.py`.
- **Por qué:** no se usa `Pipeline`; el `StandardScaler` se ajusta sobre todo `X_train` y luego se corre la validación cruzada, con fuga leve. No hay `stratify` en la división de clasificación. La métrica de CV es `accuracy` fija, mala para datos desbalanceados. `random_state=42` se repite unas 20 veces.
- **Solución:** `Pipeline` con `ColumnTransformer`, validación cruzada estratificada, métrica configurable (accuracy balanceada, F1, ROC-AUC) y una semilla central.

### 11. Estimadores globales a nivel de módulo
- **Severidad:** Media
- **Módulos:** `entrenador.py` (diccionarios de modelos).
- **Por qué:** son instancias creadas al importar; en Streamlit implica estado compartido entre sesiones y reruns.
- **Solución (verificar si se clonan antes de entrenar):** factories o `sklearn.base.clone`.

### 12. Estado de sesión disperso
- **Severidad:** Media
- **Módulos:** `session_manager.py` y todas las páginas.
- **Por qué:** 39 claves string distintas y más de 200 accesos directos a `st.session_state` desde las páginas (126 solo en `02` y `04`). El mismo concepto tiene dos claves (`predictores` y `variables_predictoras`) con fallbacks. `SessionManager` mezcla estado, formato de UI y persistencia. El flujo de datos depende de un DataFrame mutable en sesión y no se encontró linaje de las transformaciones.
- **Solución:** un `AppState` tipado con accesores, una sola clave por concepto, migrando página por página.

### 13. Módulos gigantes que mezclan cálculo y gráficos
- **Severidad:** Media
- **Módulos:** `evaluador.py` (1.277 líneas), `visualizador.py` (898), `ui/validacion_cruzada/visualizacion.py` (698), `entrenador.py` (725), `generador.py` (531).
- **Solución:** separar métricas (puras) de gráficos y dividir el reporte en un constructor por secciones.

### 14. Código muerto
- **Severidad:** Media
- **Módulos:** 27 funciones (~1.580 líneas) según vulture, 60% de confianza (verificar).
- **Dónde:** 11 funciones de `evaluador.py` (785 de sus 1.277 líneas), `limpiador.py`, `formateador.py`, `transformador.py`, `autenticador.py`, entre otros.
- **Solución:** borrar con la red de tests de la fase 0, tras confirmar que no hay uso dinámico.

### 15. Duplicación
- **Severidad:** Media
- **Módulos:** `transformador.py`, `formateador.py`, `configurador.py`, `entrenador.py`, `modelos_db.py`.
- **Por qué:**
  - `estandarizar_fechas` y `convertir_unidades` existen en `transformador` y en `formateador`; `convertir_unidades` no se usa en ninguno.
  - `configurador.py` es un wrapper que solo delega en `modelos_db`.
  - `obtener_ultimo_benchmarking` y `obtener_benchmarking_por_id` están duplicadas entre `entrenador` y `modelos_db`.
- **Solución:** una sola implementación por función.

### 16. Dependencias
- **Severidad:** Media
- **Módulos:** `requirements.txt`.
- **Por qué:** es un `pip freeze` de 155 paquetes con un encabezado comentado que lista módulos de la stdlib. No se importan, entre otros: mlflow, databricks-sdk, boto3, fastapi, Flask, docker, GitPython, mcp, catboost, lightgbm, xgboost, lazypredict, yellowbrick, umap-learn, sqlalchemy, alembic, PyPDF2, reportlab, pdfkit. `chardet` se usa pero no está declarado.
- **Impacto:** más superficie de CVE, instalaciones lentas, despliegues frágiles.
- **Solución:** `pyproject.toml` con unas 15 dependencias directas y un lockfile aparte.

### 17. Manejo de errores que oculta fallas
- **Severidad:** Media
- **Módulos:** transversal.
- **Por qué:** 125 `except Exception`, 11 con `pass` o `continue`. Funciones como `guardar_dataset` o `serializar_modelo` devuelven `None` en vez de propagar.
- **Solución:** excepciones de dominio, que las páginas capturan y muestran.

### 18. Datos dentro del repositorio
- **Severidad:** Media
- **Módulos:** `data/datasets/` (un parquet de 1,6 MB versionado).
- **Por qué:** `.gitignore` solo ignora `*.db`. En un contexto farmacéutico conviene confirmar que no sean datos reales o confidenciales.
- **Solución:** ignorar `data/` y purgar el historial si corresponde.

### 19. Higiene y nomenclatura
- **Severidad:** Baja
- **Módulos:** páginas 00, 01, 02, 04 y 07; `logger.py`; `session_manager.py`; `datos/*`.
- **Por qué:** `sys.path.append` en 5 páginas; mezcla de español e inglés (`guardar_estado` junto a `get_dataset_info`); nombres casi iguales (`corregir_tipo_datos` y `corregir_tipos_datos`); `setup_logger` se invoca por página y rearma handlers en cada rerun; `SQLiteHandler` deduce la acción parseando el texto del mensaje.
- **Solución:** paquete instalable en modo editable, un idioma para identificadores y un logger configurado una sola vez.

### 20. Documentación desfasada
- **Severidad:** Baja
- **Módulos:** `README.md`, docstrings.
- **Por qué:** el README pesa 24 KB y mezcla historias de usuario, pantallas y arquitectura. Varios docstrings dicen "SQLite" cuando el código soporta Supabase.
- **Solución:** README corto, `docs/arquitectura.md` y ADRs breves (backend, auditoría, modelos).

---

## B. Roadmap de refactorización por fases

Los plazos son órdenes de magnitud para una persona.

| Fase | Contenido | Orden de magnitud |
|---|---|---|
| **0. Red de seguridad** | `pyproject.toml`, ruff, pytest y CI; `log_audit` keyword-only y corrección de llamadas (#1); secreto de cookie fuera del código (#8); limpiar dependencias (#16); `.gitignore` de datos (#18); tests de caracterización | ~1 semana |
| **1. Limpieza** | Borrar código muerto y duplicados (#14, #15); `config.py` central, sin Streamlit en el negocio (#6); un único punto de auditoría robusto en UTC (#2, #17) | 1 a 2 semanas |
| **2. Persistencia** | Repositorios con interfaz y una sola definición de esquema con migraciones (#5); artefactos de modelo con hash (#7) | 2 a 3 semanas |
| **3. Capas** | Extraer `services/` y adelgazar las páginas, empezando por 06 y 05 (#4); `AppState` tipado (#12); partir evaluador, visualizador y generador (#13); quitar la caché con efectos (#9) | 2 a 3 semanas |
| **4. ML y madurez** | `Pipeline`, estratificación y métricas configurables (#10, #11); registro simple de modelos; autorización por rol; documentación y ADRs (#19, #20) | continuo |

## C. Acciones de mayor simplificación con menor esfuerzo

| Acción | Esfuerzo | Efecto |
|---|---|---|
| `log_audit` keyword-only y corregir las 78 llamadas | horas | Repara la trazabilidad y evita regresiones |
| Borrar las ~1.580 líneas de código muerto y las funciones duplicadas | 1 día, con tests | Reduce ~11% del código |
| Podar `requirements.txt` a las dependencias directas | 2 horas | Instalación más rápida y menos CVE |
| Mover el `cookie_key` y la key de Supabase a secrets | 1 hora | Cierra la exposición más obvia |
| Ruff en CI | 2 horas | Detecta imports sin uso y `except: pass` |
| Quitar los `sys.path.append` con instalación en modo editable | 1 hora | Elimina un hack en 5 páginas |
| Eliminar el wrapper `configurador.py` | 1 hora | Menos indirección |

## D. Arquitectura objetivo (incremental, sin reescribir)

```
analitica-farma/
├─ app.py                 # solo composición: config + navegación
├─ pages/                 # ≤150 líneas c/u: renderizar y llamar a services
├─ src/
│  ├─ ui/                 # único lugar con `import streamlit`; AppState tipado, componentes
│  ├─ services/           # casos de uso: cargar_dataset, entrenar, evaluar, explicar, reportar
│  │                      #   → orquestan dominio + persistencia y emiten la auditoría
│  ├─ domain/
│  │  ├─ datos/           # validar, limpiar, transformar (funciones puras sobre DataFrames)
│  │  └─ ml/              # pipelines, métricas, explicabilidad (puro; gráficos separados)
│  └─ infra/
│     ├─ db/              # repositorios (interfaz + implementación), migraciones
│     ├─ storage/         # datasets y artefactos de modelo con hash
│     ├─ audit/           # servicio de auditoría append-only, UTC
│     └─ config.py        # env/secrets, leído una vez
├─ tests/                 # domain (unitarios), services (con repos fake), un smoke de UI
└─ pyproject.toml
```

**Reglas de dependencia**

- `ui → services → domain`.
- `services → infra`, siempre por interfaces.
- `domain` no importa nada de afuera.

Hoy es al revés en dos puntos: casi todo el negocio importa `audit.logger` y parte de `datos` importa Streamlit. En el diseño objetivo audita `services`, no el dominio.

**Mapeo desde la estructura actual**

- `src/datos` → `domain/datos`
- `src/modelos` → `domain/ml` (cálculo) y `ui` (gráficos de `visualizador`)
- `src/database` → `infra/db`
- `src/audit` → `infra/audit`
- `src/state` + `src/ui` → `ui`
- `src/reportes` → `services` (orquestación) con el armado del PDF aislado

## E. Métricas de calidad

**Medidas**

| Métrica | Hoy | Objetivo tras fase 3 |
|---|---|---|
| Líneas / archivos | 13.8k / 56 | ~11k / ~60 |
| % de código en páginas | 29% | <12% |
| CC promedio | 5,9 (B) | ≤5 |
| Bloques en C o peor | 30 (3 en F) | <10 (ninguno en F) |
| Cobertura de tests | 0% | 60% o más en domain y services |
| Código muerto | ~1.580 líneas | ~0 |
| Dependencias | 155 | ~15 directas y un lock |
| Llamadas de auditoría con argumentos desordenados | ≥42 | 0 (garantizado por la firma) |

**Estimación subjetiva** (juicio del analista, no medición)

| Dimensión | Hoy | Objetivo |
|---|---|---|
| Mantenibilidad | 5/10 | 8/10 |
| Testabilidad | 2/10 | 8/10 |
| Seguridad | 4/10 | 7/10 |
| Trazabilidad / auditoría | 3/10 | 8/10 |
| Rigor de ML | 5/10 | 8/10 |
