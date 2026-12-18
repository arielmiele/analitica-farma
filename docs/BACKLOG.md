# Backlog ejecutable: analitica-farma

Fecha: 6 de diciembre de 2026.
Base: los 18 hallazgos de severidad Alta y Media de `validacion-auditoria-analitica-farma.md`, con las correcciones que ese documento aplica. Los hallazgos de severidad Baja no se validaron y quedan fuera.

Restricciones respetadas:
- Un único desarrollador, sin Scrum ni ceremonias.
- Pocas épicas y tareas grandes (5 épicas, 14 issues).
- Sin reescritura del proyecto y sin cambio de tecnología. La capa de datos sigue usando `sqlite3` y el cliente de Supabase; no se incorporan ORMs ni herramientas nuevas de migración.

---

## 1. Cómo usar esto en GitHub (mínimo indispensable)

- **Épicas = Milestones** de GitHub (5). No hace falta crear issues "épica" aparte: el milestone ya agrupa y muestra el avance.
- **Issues = las 14 tareas de la sección 3**, pegadas tal cual. Cada una ya trae criterios de aceptación como lista de casillas.
- **Etiquetas** (solo cinco): `bug`, `refactor`, `seguridad`, `ml`, `decisión`. `decisión` marca los issues que obligan a elegir algo y a anotarlo en `docs/DECISIONES.md`.
- **Sin tablero de proyecto.** La lista ordenada de la sección 5 es tu tablero.
- **Cierre de un issue:** el commit o PR usa `Closes #N`, y se agrega una línea al `CHANGELOG.md` (ver sección 6).

Formato de cada issue (siempre el mismo, para no pensar):

```
Título
Hallazgos: H# (referencia a la validación)
Depende de: #N
Esfuerzo: X–Y días enfocados
Alcance: qué se toca, con archivos y líneas
Criterios de aceptación: casillas verificables
Decisión a registrar: qué hay que anotar en DECISIONES.md (si aplica)
```

---

## 2. Épicas

| Épica | Qué resuelve | Hallazgos | Issues | Esfuerzo (días) |
|---|---|---|---|---|
| **E1. Auditoría y errores confiables** | La traza de auditoría registra lo que dice registrar y los fallos dejan de ser invisibles | H1, H2, H17 | #1, #2, #3 | 3,5–6 |
| **E2. Red de seguridad e higiene del repo** | Tests, CI, dependencias, datos fuera de Git, secretos y código muerto | H3, H8, H14, H15, H16, H18 | #4, #5, #6, #7 | 4–6,5 |
| **E3. Capas y páginas delgadas** | El negocio sale de las páginas y de Streamlit; estado de sesión ordenado; módulos grandes partidos | H4, H6, H9, H12, H13 | #8, #9, #10, #11 | 9–14,5 |
| **E4. Persistencia y artefactos de modelo** | Un solo punto de decisión de backend y modelos guardados con verificación de integridad | H5, H7 | #12, #13 | 5–8 |
| **E5. Rigor de ML** | Escalado dentro de la validación, partición estratificada, semilla única y estimadores sin estado compartido | H10, H11 | #14 | 2–3,5 |

Total: **≈ 24 a 39 días de trabajo enfocado** (5 a 8 semanas a tiempo completo; calcular el doble o más si es tiempo parcial).

Cobertura de hallazgos:

| Hallazgo | Issue | Hallazgo | Issue |
|---|---|---|---|
| H1 Auditoría con campos cruzados | #1 | H10 Rigor de ML | #14 |
| H2 Auditoría silenciosa y mutable | #2 | H11 Estimadores globales | #14 |
| H3 Sin tests ni CI | #4 | H12 Estado de sesión disperso | #9 |
| H4 Lógica de negocio en páginas | #10 | H13 Módulos gigantes | #11 |
| H5 Doble backend duplicado | #12 | H14 Código muerto | #6 |
| H6 Negocio importa Streamlit | #8 | H15 Funciones paralelas | #6 |
| H7 Modelos con joblib en la base | #13 | H16 Dependencias | #5 |
| H8 Autenticación y secretos | #7 | H17 Errores silenciados | #3 (y #2) |
| H9 Caché con efectos secundarios | #10 | H18 Datos en el repo | #5 |

El hallazgo adicional de la validación (conexiones `sqlite3` directas en `evaluador.py`) se cubre en #11.

---

## 3. Issues

### Épica E2. Red de seguridad e higiene del repo

#### #4. Red de seguridad: pytest, ruff y CI
- **Hallazgos:** H3
- **Depende de:** nada. Es el primer issue.
- **Esfuerzo:** 1,5–2 días
- **Alcance:** configuración de pytest y ruff en un único archivo de proyecto; flujo de GitHub Actions que corre ruff y pytest en cada push; tests de caracterización iniciales de `src/datos` (validador, limpiador, transformador) y de `entrenador` (preparación de datos y entrenamiento con un dataset sintético pequeño). Caracterizar significa fijar el comportamiento actual, aunque no sea el ideal.
- **Criterios de aceptación:**
  - [ ] La CI corre y queda en verde en `main`.
  - [ ] Existe un comando único y documentado en el README para correr los tests en local.
  - [ ] Hay al menos 20 tests que cubren caminos de `src/datos` y de `entrenador`, con datos sintéticos (nunca el parquet versionado).
  - [ ] Ruff está configurado: los hallazgos actuales quedan en una lista de excepciones explícita y no se admiten hallazgos nuevos.
- **Decisión a registrar:** reglas de ruff elegidas y por qué.

#### #7. Secretos y sesión
- **Hallazgos:** H8
- **Depende de:** #4
- **Esfuerzo:** 0,5–1 día
- **Alcance:** `pages/00_Logueo.py:44-46` (`cookie_key` literal, `cookie_expiry_days=0`); `rol` (se guarda y se muestra en `sidebar.py:96`, pero ninguna condición lo evalúa); carga de credenciales de todos los usuarios activos en cada ejecución del login (`00_Logueo.py:40`).
- **Criterios de aceptación:**
  - [ ] No queda ningún secreto literal en el repo (búsqueda de `cookie_key` y de claves de acceso sin resultados).
  - [ ] La app lee el secreto desde secrets o variables de entorno y, si falta, falla con un mensaje claro.
  - [ ] El valor anterior del `cookie_key` se reemplaza: quedó en el historial de un repositorio público, así que se considera comprometido.
  - [ ] Se verificó qué hace `cookie_expiry_days=0` en la versión instalada de `streamlit-authenticator` y se fijó un valor deliberado.
  - [ ] Decisión tomada sobre `rol`: o se aplica para acciones concretas (con un test) o queda documentado como dato informativo.
  - [ ] Decisión tomada sobre la carga de credenciales en cada ejecución del login.
- **Decisión a registrar:** política de `rol`; valor de expiración de sesión; si se mantiene la carga actual de credenciales.

#### #5. Dependencias y datos fuera del repo
- **Hallazgos:** H16, H18
- **Depende de:** #4
- **Esfuerzo:** 1–1,5 días
- **Alcance:** `requirements.txt` (155 paquetes; 24 no se importan, 9 de ellos son transitivos de `mlflow`/`lazypredict`; los 15 restantes son mlflow, boto3, mcp, catboost, lazypredict, yellowbrick, umap-learn, PyPDF2, reportlab, pdfkit, loguru, statsmodels, imbalanced-learn, missingno, scikit-plot); `chardet` usado en `cargador.py:19` pero no declarado (tiene fallback a `latin-1`); `data/datasets/502753d6-….parquet` versionado y sin regla de ignore.
- **Criterios de aceptación:**
  - [ ] La app instala desde cero con el nuevo archivo de requisitos, arranca y los tests pasan.
  - [ ] Cada uno de los 15 paquetes está eliminado o tiene una razón anotada para conservarlo.
  - [ ] El encabezado de `requirements.txt` ya no lista módulos de la biblioteca estándar.
  - [ ] Decisión tomada sobre `chardet` (declararlo o aceptar el fallback).
  - [ ] Se inspeccionó el contenido del parquet (aún no se hizo) y se decidió qué hacer con él.
  - [ ] `git ls-files data` solo muestra los `.gitkeep`; `.gitignore` cubre los datasets generados.
  - [ ] Decisión registrada sobre purgar o no el historial de Git, tomada después de ver el contenido del parquet.
- **Decisión a registrar:** criterio para conservar o quitar dependencias; destino del parquet y del historial.

#### #6. Eliminar código muerto y consolidar funciones paralelas
- **Hallazgos:** H14, H15
- **Depende de:** #4, #5
- **Esfuerzo:** 1–2 días
- **Alcance:** las 28 funciones sin referencias (1.588 líneas): 11 en `evaluador.py` (785 líneas), `autenticador.validar_usuario`, `SessionManager.reset_analysis` y `clear_user`, y las demás listadas en la validación (excluido `footer`, falso positivo). En `formateador.py` solo se usa `persistir_dataframe`. `estandarizar_fechas` y `convertir_unidades` existen en `transformador.py` y `formateador.py` con implementaciones distintas.
- **Criterios de aceptación:**
  - [ ] Cada una de las 28 funciones está eliminada o tiene un motivo escrito para conservarla.
  - [ ] No quedan funciones sin referencias (vulture a confianza 60%), salvo una lista de excepciones justificada.
  - [ ] `evaluador.py` ya no contiene las 11 funciones muertas.
  - [ ] Existe una sola implementación de `estandarizar_fechas` y, si se conserva, de `convertir_unidades`.
  - [ ] Tests y arranque de la app pasan.
- **Decisión a registrar:** si `convertir_unidades` se conserva (hoy no la llama nadie) o se descarta.

---

### Épica E1. Auditoría y errores confiables

#### #1. Corregir el orden de argumentos de la auditoría
- **Hallazgos:** H1
- **Depende de:** #4
- **Esfuerzo:** 0,5–1 día
- **Alcance:** las 42 llamadas a `log_audit` que pasan `(id_sesion, usuario, ACCIÓN, módulo, mensaje)` en vez del orden de la firma `(usuario, accion, entidad, id_entidad, detalles)`: `visualizador.py` (17), `validacion_cruzada.py` (14), `recomendador.py` (6), `modelo_serializer.py` (4), `ui/validacion_cruzada/analisis.py` (1). Las otras 36 llamadas posicionales ya respetan el orden. Además, impedir que el error se repita.
- **Criterios de aceptación:**
  - [ ] Ninguna llamada a `log_audit` pasa los argumentos en orden incorrecto (las 78 posicionales revisadas).
  - [ ] Un test reproduce el caso de la validación: serializar un modelo con sesión y usuario conocidos y comprobar que la fila de `auditoria` tiene cada valor en su columna.
  - [ ] La firma ya no admite el uso posicional ambiguo, y un test comprueba que una llamada mal formada falla de inmediato.
  - [ ] Decisión tomada sobre los registros históricos mal formados que ya existan en la tabla.
- **Decisión a registrar:** qué se hace con los registros históricos (corregir, marcar o dejar documentados).

#### #2. Auditoría confiable: fallo visible, hora unificada, un solo camino
- **Hallazgos:** H2, parte de H17
- **Depende de:** #1, #4
- **Esfuerzo:** 1,5–2,5 días
- **Alcance:** `auditoria_db.py:24-25` y `logger.py:39-40` y `93-94` (tragan toda excepción); `auditoria_db.py:39` (hora local sin zona horaria en SQLite) frente a `TIMESTAMPTZ DEFAULT NOW()` en Supabase (`schema_supabase.sql:86`); `SQLiteHandler` (5 páginas lo crean, pero no hay ninguna llamada a `logger.info/warning/error`, así que no se dispara); inmutabilidad de la tabla (el repo no define triggers ni RLS; falta verificar el estado real en Supabase).
- **Criterios de aceptación:**
  - [ ] Si falla la escritura de auditoría, queda un rastro visible (stderr o archivo) con el evento perdido, y la app sigue funcionando; un test lo simula.
  - [ ] Ambos backends registran la fecha en UTC con el mismo formato; un test los compara.
  - [ ] `SQLiteHandler` está eliminado o tiene un uso real y probado.
  - [ ] Se verificó en Supabase si la tabla `auditoria` admite `UPDATE`/`DELETE` y el resultado quedó anotado en `docs/OPERACION.md`.
  - [ ] Existe una sección "contrato de auditoría" en `docs/MODELO-DE-DATOS.md`: significado de cada campo y quién emite cada tipo de acción.
- **Decisión a registrar:** política ante fallo de auditoría; destino de `SQLiteHandler`; política de inmutabilidad.

#### #3. Errores explícitos en lugar de silencio
- **Hallazgos:** H17
- **Depende de:** #4; conviene después de #2
- **Esfuerzo:** 1,5–2,5 días
- **Alcance:** los 14 bloques que tragan la excepción (`pass` o `continue`): `05_Entrenar_Modelos.py:327`, `logger.py:39` y `93`, `auditoria_db.py:24`, `backend.py:25`, `supabase_conn.py:30`, `datasets_db.py:188` y `245`, `cargador.py:34`, `transformador.py:166`, `validador.py:187` y `275`, `entrenador.py:468`, `session_manager.py:214`; funciones que devuelven `None` ante error (`modelo_serializer.py:44` y `77`; `datasets_db.py:73-74` y `170-171`). Los 125 `except Exception` se revisan por clase, sin obligación de cambiarlos todos.
- **Criterios de aceptación:**
  - [ ] Ruff (reglas S110/S112) no reporta hallazgos, o cada excepción deliberada lleva un comentario que la justifica (por ejemplo, las lecturas opcionales de configuración).
  - [ ] Las funciones que hoy devuelven `None` ante un fallo devuelven o lanzan algo distinguible, y cada llamador lo maneja.
  - [ ] Las páginas muestran al usuario el error en lugar de continuar con datos vacíos.
  - [ ] Cada función modificada tiene un test del camino de error.
- **Decisión a registrar:** criterio para distinguir un `except` deliberado de uno que oculta fallas.

---

### Épica E3. Capas y páginas delgadas

#### #8. Configuración central y negocio sin Streamlit
- **Hallazgos:** H6
- **Depende de:** #4, #6
- **Esfuerzo:** 1–2 días
- **Alcance:** `cargador.py:8` y `190`, `formateador.py:6` y `294` (importan Streamlit y usan `st.session_state`); `backend.py:21` y `supabase_conn.py:26` (leen `st.secrets` dentro de un `try`); `session_manager.py:5` (importa `sesiones_db`).
- **Criterios de aceptación:**
  - [ ] Una búsqueda de `import streamlit` en `src/` fuera de `ui/` y `state/` no da resultados.
  - [ ] La lectura de `st.secrets` ocurre en un único adaptador; el resto del código recibe valores ya resueltos.
  - [ ] `cargador` y `formateador` se pueden importar y ejecutar en un test sin Streamlit.
  - [ ] Decisión tomada sobre si el gestor de estado sigue importando la capa de sesiones de base de datos.
  - [ ] La app arranca y pasa la checklist de humo (ver `docs/OPERACION.md`).
- **Decisión a registrar:** dónde vive la configuración y qué módulo es el único autorizado a tocar `st.secrets`.

#### #9. Estado de sesión único y tipado
- **Hallazgos:** H12
- **Depende de:** #4, #6
- **Esfuerzo:** 1,5–2,5 días
- **Alcance:** 38 claves distintas y 210 accesos directos en `pages/` (`04_Configurar_Datos` 71, `02_Validar_Datos` 63, `01_Cargar_Datos` 30, `03_Analizar_Calidad` 21); claves duplicadas `predictores` y `variables_predictoras` (`session_manager.py:50`, `53`, `84-85`; `01_Cargar_Datos.py:109` y `245`); texto de interfaz dentro del gestor de estado (`session_manager.py:58`, `'Local (SQLite)'`).
- **Criterios de aceptación:**
  - [ ] Existe una sola clave por concepto: desaparece `predictores`.
  - [ ] Todas las claves de negocio están definidas en un único lugar.
  - [ ] Los accesos directos a `st.session_state` en `pages/` bajan de 210 a 20 o menos (solo claves de widgets).
  - [ ] El texto de interfaz sale del gestor de estado.
  - [ ] Un test cubre el reinicio y la limpieza de estado (`reset_analysis`, cierre de sesión, o sus reemplazos).
  - [ ] La checklist de humo completa (cargar, validar, configurar, entrenar) pasa a mano.
- **Decisión a registrar:** nombre canónico de las claves que se unifican.

#### #10. Servicios de entrenamiento y evaluación, y páginas delgadas
- **Hallazgos:** H4, H9
- **Depende de:** #3, #8, #9, #14
- **Esfuerzo:** 4–6 días
- **Alcance:** `05_Entrenar_Modelos.py` (`main` complejidad 66; preprocesamiento de columnas en líneas 296-330 y 365); `06_Evaluar_Modelos.py` (un único `main()` de las líneas 40 a 1008, complejidad 97; cómputo con `numpy` en 334-358, 468 y 508); `08_Recomendar_Modelo.py` (`mostrar_recomendacion` complejidad 28); `ejecutar_benchmarking_cached` (`05_Entrenar_Modelos.py:21-38`) que audita y lee la sesión dentro de una función cacheada, con `trigger_key` como mecanismo de invalidación. Las páginas `02` y `04` quedan fuera: son interfaz y estado, no cómputo.
- **Criterios de aceptación:**
  - [ ] Ninguna función de `pages/` supera complejidad 15 (medida con radon).
  - [ ] Las páginas 05, 06 y 08 no contienen preprocesamiento ni cómputo de negocio con `numpy`/`pandas`.
  - [ ] Volver a renderizar la página no reentrena ni duplica auditoría, y cada entrenamiento real genera sus eventos de auditoría una única vez (test del servicio más checklist manual).
  - [ ] `trigger_key` desaparece.
  - [ ] Los flujos de 05, 06 y 08 pasan la checklist de humo.
- **Decisión a registrar:** cómo se evita reentrenar al redibujar la página (sin caché con efectos secundarios) y dónde viven los resultados.

#### #11. Partir módulos grandes y separar cálculo de gráficos
- **Hallazgos:** H13 y el hallazgo adicional de `sqlite3` directo
- **Depende de:** #6; conviene después de #12
- **Esfuerzo:** 2,5–4 días
- **Alcance:** `evaluador.py` (1.277 líneas; quedan cerca de 490 tras #6; abre `sqlite3.connect` directo en las líneas 45, 140, 220 y 415 y usa `matplotlib`); `visualizador.py` (898); `ui/validacion_cruzada/visualizacion.py` (698); `entrenador.py` (725); `generador.py` (531, `generar_reporte_completo` complejidad 61).
- **Criterios de aceptación:**
  - [ ] Ninguno de los cinco módulos supera 600 líneas.
  - [ ] `evaluador.py` no importa `sqlite3` ni `matplotlib`, y accede a datos solo por la capa de datos.
  - [ ] `generar_reporte_completo` baja a complejidad 15 o menos.
  - [ ] Las métricas puras tienen tests.
  - [ ] Un reporte PDF de muestra, generado con datos sintéticos antes y después del cambio, mantiene el mismo contenido (comparación manual).
- **Decisión a registrar:** criterio de corte entre cálculo (puro) y gráficos.

---

### Épica E4. Persistencia y artefactos de modelo

#### #12. Un solo punto de decisión de backend en la capa de datos
- **Hallazgos:** H5
- **Depende de:** #2, #8
- **Esfuerzo:** 3–5 días
- **Alcance:** 22 puntos de despacho `get_backend() == "supabase"` en 7 módulos (auditoría 1, datasets 5, init 1, modelos 7, reportes 2, sesiones 3, usuarios 3); 45 funciones `_*_sqlite` / `_*_supabase`; 21 sitios que abren una conexión SQLite; esquema duplicado en `init_db.py:10-106` y `schema_supabase.sql:7-108` (8 tablas iguales). Se mantiene `sqlite3` y el cliente de Supabase: no se incorpora ORM ni herramienta de migraciones.
- **Criterios de aceptación:**
  - [ ] La decisión de backend se toma en un único lugar y el resto del código no consulta `get_backend()`.
  - [ ] Cada entidad agrupa sus dos implementaciones detrás de las mismas funciones públicas.
  - [ ] La conexión SQLite la abre y cierra un único helper (los 21 sitios migrados).
  - [ ] Un test compara tablas y columnas de ambos esquemas y falla si divergen.
  - [ ] Hay tests de las operaciones principales sobre SQLite; para Supabase se decide si se prueba con un doble o a mano.
  - [ ] Las funciones públicas de `database/` no cambian para quien las llama, o los cambios quedan listados en el `CHANGELOG.md`.
- **Decisión a registrar:** si se mantienen ambos backends con igual jerarquía o uno es el principal; cómo se prueba Supabase.

#### #13. Integridad de los modelos guardados
- **Hallazgos:** H7
- **Depende de:** #3, #12
- **Esfuerzo:** 2–3 días
- **Alcance:** `modelo_serializer.py` (`joblib.dump` en la línea 26, `joblib.load` en la 60, contenido en base64); los modelos viajan dentro de `resultados_completos` (`entrenador.py:456`, `modelos_db.py:93`); no hay hash ni versión de scikit-learn; la documentación de `supabase_conn.py:7` pide la `service_role` key.
- **Criterios de aceptación:**
  - [ ] Cada modelo guardado lleva un hash SHA-256 y metadatos: versión de scikit-learn, fecha, id de dataset y parámetros.
  - [ ] La carga verifica el hash antes de `joblib.load`; si no coincide o falta, falla con un error explícito y un evento de auditoría, sin deserializar.
  - [ ] Un test con un artefacto alterado comprueba ese comportamiento.
  - [ ] Decisión tomada sobre los modelos antiguos que no tienen hash (cargar con advertencia o invalidar).
  - [ ] Se verificó qué clave usa realmente el despliegue de Supabase y el resultado quedó anotado en `docs/OPERACION.md`.
- **Decisión a registrar:** dónde viven los artefactos (columna actual u otro lugar) y política para modelos sin hash.

---

### Épica E5. Rigor de ML

#### #14. ML correcto: validación sin fuga, partición, semilla y estimadores propios
- **Hallazgos:** H10, H11
- **Depende de:** #4
- **Esfuerzo:** 2–3,5 días
- **Alcance:** `entrenador.py`: `train_test_split` sin estratificar (líneas 134-135); `StandardScaler` ajustado sobre todo `X_train` antes de `cross_val_score` (139-141, 219, 232); métrica de validación cruzada fija en `accuracy` para clasificación; `random_state=42` repetido 20 veces (14 en `entrenador.py`, 3 en `validacion_cruzada.py`, 2 en `ui/validacion_cruzada/configuracion.py`, 1 en `explicador.py`); `CLASSIFICATION_MODELS` y `REGRESSION_MODELS` son instancias globales (líneas 48-70) que se reentrenan en cada ejecución sin copiar (307, 335, 196, 199). La validación cruzada ya es estratificada por defecto con `cv=5` y clasificador; no hay que tocar eso.
- **Criterios de aceptación:**
  - [ ] El escalado se ajusta solo con los datos de entrenamiento de cada pliegue; un test con un dataset sintético lo comprueba.
  - [ ] La partición de clasificación es estratificada cuando las clases lo permiten; si no lo permiten, avisa con un mensaje claro.
  - [ ] La métrica de validación cruzada deja de ser fija y admite al menos una alternativa pensada para clases desbalanceadas.
  - [ ] La semilla está definida en un único lugar (no quedan literales `random_state=42` fuera de él).
  - [ ] Cada benchmarking entrena copias nuevas de los estimadores; un test comprueba que dos ejecuciones consecutivas no comparten objetos ni estado ajustado.
  - [ ] Se comparan las métricas antes y después sobre un dataset sintético y se anota en el `CHANGELOG.md` que los benchmarkings guardados antes del cambio no son comparables.
- **Decisión a registrar:** métrica por defecto; comportamiento cuando una clase tiene muy pocas muestras para estratificar.

---

### Agregados durante #4

Surgieron al escribir los tests; no son parte de la auditoría original. Se ejecutan después de #1. El orden vigente está en `REFACTOR.md`.

#### #15. Las variables categóricas no llegan al modelo
- **Épica:** E5 · **Depende de:** #4 · **Esfuerzo:** 0,5–1 día
- **Alcance:** `entrenador.preparar_datos_para_ml`: el one-hot genera columnas `bool` que el filtro de no numéricas elimina. También la usa `09_Explicar_Modelo.py`.
- **Criterios de aceptación:**
  - [ ] Las columnas generadas por el one-hot llegan al modelo como numéricas.
  - [ ] El test `test_preprocesar_pierde_las_variables_categoricas` se actualiza para exigir lo contrario.
  - [ ] Un benchmarking con solo variables categóricas entrena.
  - [ ] Decisión tomada sobre los modelos ya guardados, entrenados sin esas columnas.
  - [ ] Se anota en `REFACTOR.md` que los benchmarkings anteriores con variables categóricas no son comparables.
  - [ ] Pasa la verificación manual de `REFACTOR.md`.
- **Decisión a registrar:** qué pasa con los modelos guardados antes del cambio.

#### #16. Validar Datos: correcciones de tipo y extracción de fechas no funcionan
- **Épica:** E3 · **Depende de:** #4 · **Esfuerzo:** 0,5–1 día
- **Alcance:** `pages/Datos/02_Validar_Datos.py`: pasa el texto de la opción como `tipo_destino` de `corregir_tipo_datos`, y como `id_sesion` las variables de fecha elegidas (`extraer_variables_fecha`) y la lista de columnas en `detectar_duplicados` (la página no permite elegirlas: siempre usa todas).
- **Criterios de aceptación:**
  - [ ] Cada opción que muestra la pantalla se aplica sin error; las de "Mantener" no modifican la columna.
  - [ ] Decisión tomada sobre "Convertir a categórica", que hoy no está soportado.
  - [ ] La extracción crea solo las variables elegidas y audita con el `id_sesion` correcto.
  - [ ] La detección de duplicados audita con el `id_sesion` correcto.
  - [ ] Hay tests de la traducción de opciones y de la extracción.
- **Decisión a registrar:** qué hace cada opción.

#### #17. Reporte PDF: la interpretabilidad sale vacía y faltan datos
- **Épica:** E3 · **Depende de:** #4 · **Esfuerzo:** 0,5–1 día
- **Alcance:** `09_Explicar_Modelo.py` guarda las importancias SHAP en un formato que `reportes/generador.py` no entiende; el reporte además pierde el nombre del dataset y el criterio de selección.
- **Criterios de aceptación:**
  - [ ] El gráfico y el ranking SHAP muestran cada variable con su importancia.
  - [ ] El reporte muestra el nombre del dataset cargado y el criterio elegido.
  - [ ] Un test genera el reporte con datos sintéticos y cubre los tres casos.
  - [ ] Pasa la verificación manual de `REFACTOR.md`.

#### #18. SHAP falla en modelos de clasificación
- **Épica:** E5 · **Depende de:** #14 · **Esfuerzo:** 0,5–1 día
- **Alcance:** `explicador.obtener_importancias_shap` falla en 14 de las 16 combinaciones de clasificación (8 modelos, binaria y multiclase). Con muestra, el gráfico recibe todas las filas.
- **Criterios de aceptación:**
  - [ ] Los 8 modelos se explican en binaria y en multiclase.
  - [ ] La pantalla y el reporte dicen qué se explica.
  - [ ] El gráfico funciona cuando se usa una muestra.
  - [ ] Hay tests.
  - [ ] Pasa la verificación manual de `REFACTOR.md`.
- **Decisión a registrar:** qué clase se muestra en binaria y cómo se presenta multiclase.

---

## 4. Dependencias entre issues

| Issue | Depende de | Notas |
|---|---|---|
| #4 | nada | Primero de todo |
| #1 | #4 | |
| #7 | #4 | Independiente del resto |
| #5 | #4 | |
| #6 | #4, #5 | |
| #2 | #1, #4 | |
| #3 | #4 (y #2 recomendado) | |
| #8 | #4, #6 | Menos código que mover tras #6 |
| #14 | #4 | Independiente de las capas |
| #9 | #4, #6 | |
| #12 | #2, #8 | |
| #13 | #3, #12 | |
| #11 | #6 (y #12 recomendado) | |
| #10 | #3, #8, #9, #14 | El último: es el más grande y toca más cosas |

```mermaid
graph LR
  4["#4 Tests/CI"] --> 1["#1 Auditoría: orden"]
  4 --> 5["#5 Dependencias/datos"]
  4 --> 7["#7 Secretos"]
  4 --> 14["#14 ML correcto"]
  5 --> 6["#6 Código muerto"]
  1 --> 2["#2 Auditoría confiable"]
  2 --> 3["#3 Errores explícitos"]
  6 --> 8["#8 Config sin Streamlit"]
  6 --> 9["#9 Estado de sesión"]
  6 --> 11["#11 Partir módulos"]
  2 --> 12["#12 Capa de datos"]
  8 --> 12
  3 --> 13["#13 Integridad de modelos"]
  12 --> 13
  12 -.recomendado.-> 11
  3 --> 10["#10 Servicios y páginas"]
  8 --> 10
  9 --> 10
  14 --> 10
```

---

## 5. Orden de ejecución recomendado

| Fase | Orden | Esfuerzo (días) | Qué se obtiene |
|---|---|---|---|
| **0. Base** | #4 → #1 → #7 → #5 | 3,5–5,5 | CI funcionando, auditoría correcta, secreto fuera del código, repo limpio |
| **1. Confianza** | #6 → #2 → #3 | 4–7 | Menos código que mantener, auditoría que no falla en silencio, errores visibles |
| **2. Núcleo** | #8 → #14 → #9 | 4,5–8 | Negocio sin Streamlit, ML correcto, estado ordenado |
| **3. Estructura** | #12 → #13 → #11 → #10 | 11,5–18 | Capa de datos única, modelos verificables, módulos y páginas manejables |

Por qué este orden:
- **Tests primero (#4).** Todo lo demás se toca con una red debajo. Es el único issue sin dependencias.
- **Auditoría antes que el resto (#1, #2).** Es el hallazgo con mayor impacto y el más barato de corregir. Cada día sin corregirlo se suman registros con campos cruzados.
- **Código muerto antes de mover código (#6).** Elimina 1.588 líneas que, de otro modo, habría que reorganizar. Reduce #8, #9 y #11.
- **Lo grande al final (#12, #13, #11, #10).** Son los de mayor riesgo y esfuerzo. Para entonces ya hay tests, auditoría confiable y menos código.
- **#14 se adelanta a #10.** Cambia el comportamiento del entrenamiento; conviene hacerlo antes de extraer servicios a su alrededor.

**Puntos naturales de corte:** al terminar la Fase 0 el proyecto ya es sensiblemente más seguro. Al terminar la Fase 1 queda con auditoría confiable y un tercio menos de funciones sin uso. Las fases 2 y 3 se pueden hacer de a un issue, sin urgencia.

---

## 6. Estructura de documentación dentro del repositorio

```
README.md                          # corto: qué es, cómo correr, cómo testear, enlaces
CHANGELOG.md                       # avances: una línea por issue cerrado
docs/
  ARQUITECTURA.md                  # capas, reglas de dependencia, mapa de módulos
  DECISIONES.md                    # registro de decisiones (un solo archivo)
  OPERACION.md                     # configuración, secretos, backends, despliegue, checklist de humo
  MODELO-DE-DATOS.md               # tablas y contrato de auditoría
  historico/                       # congelados, no se editan
    AUDITORIA-2026-12.md
    VALIDACION-AUDITORIA-2026-12.md
.github/
  workflows/ci.yml                 # ruff + pytest (se crea en #4)
  ISSUE_TEMPLATE/tarea.md          # opcional: el formato de la sección 1
```

### Documentos vivos (los que hay que mantener)

| Archivo | Para qué sirve | Cuándo se actualiza | Tamaño objetivo |
|---|---|---|---|
| `README.md` | Entrada al proyecto: qué hace, cómo instalarlo, cómo correr tests, enlaces a `docs/`. | Cuando cambia la instalación o los comandos. | Una pantalla o dos |
| `CHANGELOG.md` | Registro de avances. Una línea por issue cerrado: fecha, `#N`, qué cambió y, si corresponde, qué rompe. | Al cerrar cada issue. | Crece, pero cada entrada es de una línea |
| `docs/DECISIONES.md` | Registro de decisiones. Cada entrada: fecha, contexto en una o dos frases, decisión, alternativas descartadas, consecuencias. Un solo archivo, sin numeración formal. | Siempre que un issue marcado `decisión` se resuelve, y cuando elegís algo que te costaría reconstruir en seis meses. | Entradas de 4 a 6 líneas |
| `docs/ARQUITECTURA.md` | Capas (`ui`, servicios, dominio, persistencia), regla de quién puede importar a quién, mapa de carpetas. Es el documento al que se compara el código. | Al cerrar #8, #10, #11 y #12, o cuando cambia una regla de dependencia. | Menos de 2 páginas |
| `docs/OPERACION.md` | Variables y secretos que necesita la app (nombres, nunca valores), cómo se elige el backend, estado verificado de Supabase (inmutabilidad de auditoría, clave usada), y la **checklist de humo** de 5 minutos para probar el flujo completo a mano, ya que no hay QA. | Al cerrar #2, #7, #12 y #13, y cada vez que cambie la checklist. | Una página |
| `docs/MODELO-DE-DATOS.md` | Las 8 tablas, y el **contrato de auditoría**: qué significa cada campo, qué acciones existen y quién las emite. | Al cerrar #1 y #2, y ante cualquier cambio de esquema. | Una o dos páginas |

### Documentos congelados

- `docs/historico/AUDITORIA-2026-12.md` y `docs/historico/VALIDACION-AUDITORIA-2026-12.md`: son los archivos que generaste. Sirven de referencia de por qué existe cada issue. No se editan: si algo cambia, se refleja en los issues y en el `CHANGELOG.md`.
- El README actual referencia `docs-private/registros/HU11_…` (línea 69). Esa carpeta no está versionada. Si ya sirve para tus notas históricas, mantenerla fuera de Git es coherente con la sección siguiente.

### Regla de trabajo para no generar burocracia

Al cerrar un issue:
1. Una línea en `CHANGELOG.md`.
2. Si hubo una elección, una entrada en `docs/DECISIONES.md`.
3. Si cambió una regla de capas, una tabla o un secreto necesario, el documento vivo que corresponda.

Si nada de eso aplica, no se escribe nada.

---

## 7. Qué guardar en GitHub y qué no

### Sí, en el repositorio

| Contenido | Dónde |
|---|---|
| Código, tests, flujo de CI | `src/`, `pages/`, `tests/`, `.github/workflows/` |
| Los seis documentos vivos y los dos históricos | Ver sección 6 |
| Plantilla de issue (opcional) | `.github/ISSUE_TEMPLATE/` |
| Nombres de variables de entorno y secretos requeridos, sin valores | `docs/OPERACION.md` |
| Datos sintéticos pequeños para tests | `tests/` |

### Sí, pero en Issues y Milestones (no como archivos)

| Contenido | Dónde |
|---|---|
| El backlog y su orden | Los 14 issues |
| Discusión puntual de una tarea y notas de avance mientras se trabaja | Comentarios del issue |
| Errores nuevos que aparezcan | Issues con la etiqueta `bug` |

### No, fuera de GitHub

| Contenido | Por qué | Dónde guardarlo |
|---|---|---|
| Secretos: `cookie_key`, claves de Supabase, contenido de `.streamlit/secrets.toml` | Un repositorio público expone todo su historial; el `cookie_key` actual ya está expuesto | Secrets de Streamlit Cloud o variables de entorno; copia en un gestor de contraseñas |
| Datasets reales (incluido el parquet actual, hasta inspeccionarlo) y reportes generados con datos reales | Pueden ser confidenciales y no se quitan del historial con un simple borrado | Almacenamiento privado propio |
| Base de datos local (`*.db`) y modelos entrenados | Ya hay reglas para `*.db`; los modelos pueden contener información derivada de datos reales | Local o en el storage privado |
| Notas personales y borradores, como el contenido de `docs-private/` | No aportan al proyecto público y pueden contener contexto interno | Carpeta local o notas privadas, ignorada por Git |
| Logs de ejecución y trazas de auditoría exportadas | Contienen identificadores de usuarios y sesiones | Local; exportar solo lo necesario |
| Credenciales o datos de usuarios reales | Datos personales | La base de datos de la aplicación, nunca el repo |
