# Backlog 3: pendientes

Abierto el 21/12/2026, después de cerrar ST-1 a ST-6 ([BACKLOG_STREAMLIT.md](BACKLOG_STREAMLIT.md)).

**Objetivo:** cerrar todo lo que quedó anotado, sin agregar funcionalidades ni cambiar de tecnología. Nada queda afuera: lo que no tiene prioridad está al final, no descartado.

**Cómo se usa:** el orden de la tabla es el de ejecución y el número solo identifica la tarea (PEN-12 va antes de PEN-3). El backlog y el orden se ajustan a medida que aparecen cosas. Una tarea nueva se agrega al final con el siguiente número; si cambia el orden, se anota el motivo en la fila. Los hallazgos de origen están en «Hallazgos fuera de alcance» de [REFACTOR.md](../REFACTOR.md); al cerrar una tarea se retiran de allí.

**Punto de partida:** `main` en el PR #64, 312 tests, `ruff` limpio.

## Orden y estado

| # | Tarea | Hallazgos | Depende de | Decisión | Estado |
|---|---|---|---|---|---|
| PEN-1 | README al día y limpieza de ramas | F1, F2, F3 | — | no | Terminado |
| PEN-2 | Defectos de la matriz de confusión | E2, E3 | — | no | Terminado |
| PEN-12 | Curvas ROC y Precision-Recall con una clase ausente del test; comparación ROC en multiclase | H1, H2 | — | sí | Terminado |
| PEN-3 | Validación cruzada correcta | B1, B2, B4, B5 | — | sí | Terminado |
| PEN-4 | Fechas y conversión de tipos | C1 a C3, G1 | — | sí | Terminado |
| PEN-5 | Trazabilidad de la recomendación y del entrenamiento | D1 a D4 | — | sí | Terminado |
| PEN-6 | Imputación sin fuga | B3 | PEN-3 | sí | Terminado |
| PEN-7 | Avisos que faltan al descartar trabajo | E1 | — | sí | Terminado |
| PEN-8 | Pestañas y recálculo | E4 | — | sí | Terminado |
| PEN-9 | Reporte: secciones y regeneración | G2, G3 | PEN-5 | sí | Terminado |
| PEN-10 | Detalles de Streamlit sin fecha | E5 | — | sí | Terminado |
| PEN-11 | Despliegue | A1 a A4 | las que se decida hacer antes | sí | Terminado |
| PEN-13 | Recomendar: modelo elegido y confirmación a la vista | I1 a I3 | — | no | Terminado |
| PEN-14 | Configuración a medio editar | J1 | — | sí | Terminado |
| PEN-15 | Guardado de entrenamientos y reportes | K1 a K3 | — | sí | Terminado |
| PEN-16 | Auditoría repetida al configurar | L1 | — | no | Terminado |
| PEN-17 | Textos «localmente» y `id_entidad` vacío en la auditoría | M1 a M3 | — | sí | Terminado |
| PEN-19 | Cambiar la contraseña | — | — | sí | Terminado |
| PEN-20 | Página «Usuarios» para el administrador | — | PEN-19 | sí | Terminado |
| PEN-18 | Cierre del proyecto en la versión 1.0.0 | — | — | sí | Terminado |

## Detalle

Cada fila de «Hallazgos» usa el código de este documento. «Dónde» y el efecto están en REFACTOR.md.

### PEN-1 · README al día y limpieza de ramas
- **F1** La tabla de historias de usuario tiene rutas viejas (`03_Validar_Datos`, `04_Analizar_Calidad`, `visualizador.py`, que ya no existe) y marca HU11 y HU12 como planificadas.
- **F2** Revisar HU14 y HU15 (¿siguen planificadas?) y las referencias a `docs-private`. Revisar las descripciones por pantalla del README contra el menú actual.
- **F3** Hecho: se borraron las 40 ramas locales mergeadas y `feature/HU11-curvas-aprendizaje-diagnostico` (sin mergear; era `1682f06`). Quedan sin tocar las 38 ramas remotas ya mergeadas y `agents/migracion-snowflake-a-sqlite`, que tiene un worktree en `C:/dev/analitica-farma.worktrees/`. Revisarlas cuando se quiera.

### PEN-2 · Defectos de la matriz de confusión
- **E2** La matriz dibujaba dos barras de color (con y sin normalizar). Hecho.
- **E3** Una clase predicha que no está en el test hacía que el gráfico saliera como figura de error y que la interpretación lanzara `IndexError` (los nombres salían del test y la matriz, del test más las predicciones). Hecho: el gráfico, los conteos y los nombres usan las mismas etiquetas (`etiquetas_matriz`, `nombres_matriz` en `services/evaluacion.datos_de_prueba`).

### PEN-3 · Validación cruzada correcta
Terminado; las decisiones están en DECISIONES.md.
- **B1** La validación cruzada y las curvas usan solo los datos de prueba (20 % por defecto). *Decisión:* usar todos los datos de entrenamiento, o mantener la prueba con un aviso.
- **B2** Las curvas de aprendizaje entrenan con las primeras filas sin mezclar; los tamaños chicos pueden tener una sola clase y fallan con `FitFailedWarning`.
- **B4** Las recomendaciones piden a la vez reducir y aumentar la complejidad del modelo.
- **B5** La métrica, los folds, los puntos, la semilla y el paralelismo de la configuración no se usan. *Decisión:* que funcionen o quitarlos de la pantalla.

### PEN-4 · Fechas y conversión de tipos
Terminado; las decisiones están en DECISIONES.md.
- **C1** El validador, el transformador y el entrenador leen `05/03/2024` como mes/día. Ver también la decisión de #16.
- **C2** La detección de columnas de fecha mira 5 valores al azar: el resultado cambia entre ejecuciones.
- **C3** Falsos positivos: un número en una columna llamada `mes` se toma por fecha de 1970, `99/99/9999` pasa por posible fecha, y la sugerencia de extraer variables de una fecha válida cuenta como problema.
- **G1** `corregir_tipo_datos`: a `bool` en modo automático `"False"` y `"0"` dan `True`; el modo `forzar` pierde el signo de los enteros y, a `int`, los decimales (`-5.9` pasa a `5`). Hoy no se alcanzan desde la interfaz.
- *Decisión:* formato por defecto, regla de detección, y si preguntar al usuario cuando es ambiguo.

### PEN-5 · Trazabilidad de la recomendación y del entrenamiento
Terminado; las decisiones están en DECISIONES.md.
- **D1** `RECOMENDACION_MODELO` y `SELECCION_MODELO` se auditan dos veces (servicio y `recomendador`), y la elección no se guarda en la base: se pierde al cerrar sesión.
- **D2** Algunas filas quedan con `usuario` `sistema` e `id_sesion` `sin_sesion` aunque hay sesión (`visualizacion`, `recomendador`).
- **D3** Un entrenamiento guardado se considera el mismo trabajo sin comparar el contenido del dataset. El benchmarking guarda `id_dataset`, que podría usarse.
- **D4** `limpiador` y `formateador` usan acciones en minúsculas, y algunas páginas ponen en `entidad` el archivo y no el módulo. *Decisión:* cambiarlo parte el historial; se puede dejar documentado.
- *Decisión:* dónde se guarda la elección del modelo y si D3 se resuelve con `id_dataset`.

### PEN-6 · Imputación sin fuga
Terminado; las decisiones están en DECISIONES.md.
- **B3** Los faltantes se imputan con la media de todo el dataset antes de partirlo: fuga menor entre prueba y pliegues. Imputar dentro del `Pipeline` cambia las métricas y no se compara con lo guardado. Va después de PEN-3 porque ambos tocan la preparación de datos.

### PEN-7 · Avisos que faltan al descartar trabajo
Terminado; las decisiones están en DECISIONES.md.
- **E1** Las correcciones de Validar y «Cambiar tipo de problema» descartan trabajo sin avisar. En ST-6 se dejó así a propósito (ver DECISIONES.md); esta tarea reabre esa decisión.

### PEN-8 · Pestañas y recálculo
Terminado; las decisiones están en DECISIONES.md.
- **E4** (hallazgo 14 de ST-3) Las pestañas ejecutan todo su contenido aunque no se vea, y Analizar Calidad recalcula las métricas en cada clic. Hay variables que una pestaña define para otra.

### PEN-9 · Reporte: secciones y regeneración
Terminado; las decisiones están en DECISIONES.md.
- **G2** El reporte anuncia las transformaciones aplicadas, pero ninguna página las guarda. *Decisión:* quitar la sección o guardarlas (sería funcionalidad nueva).
- **G3** Un reporte ya generado solo se puede rehacer si cambia algo de lo que muestra.

### PEN-10 · Detalles de Streamlit sin fecha
Terminado; las decisiones están en DECISIONES.md. Hallazgos de ST-3 que no se habían elegido:
- **E5a** (10) Los valores de los widgets se pierden al cambiar de página. Ya hay `persist_state` en parte; verificar qué falta.
- **E5b** (13) `init_db` corre en cada interacción; con Supabase es una consulta cada vez. `st.cache_resource`.
- **E5c** (15) Tablas, gráficos e imágenes sin `alt=`; el `page_title` global tapa el de cada página.
- **E5d** (16) `st.segmented_control`, `hide_index`, iconos Material y colores fijos en las curvas. Hay tests que buscan widgets por tipo y texto.

### PEN-11 · Despliegue
Terminado; las decisiones están en DECISIONES.md y los pasos para publicar, en el README. Lo que había que resolver antes de publicar:
- **A1** Configurar `AUTH_COOKIE_KEY` y `AUTH_MODEL_KEY` nuevas (el `cookie_key` anterior se considera comprometido) y `AUTH_ADMIN_PASSWORD` si la base está vacía.
- **A2** Revisar Supabase: qué clave usa el despliegue (hoy el código documenta la `service_role`) y probar con el servidor real, que nunca se probó.
- **A3** El devcontainer arranca con CORS y XSRF desactivados, y el login no limita los intentos fallidos. *Decisión:* limitar intentos sería funcionalidad nueva.
- **A4** Inspeccionar con el desarrollador `data/datasets/*.parquet` antes de decidir qué hacer (regla de #5). Hoy está ignorado y fuera del repo, pero sigue en el historial.

### PEN-12 · Evaluar: curvas ROC y Precision-Recall
Terminado; la decisión de H2 está en DECISIONES.md. Hallados en PEN-2. Los dos rompen o ensucian la página de Evaluar con datos de clasificación comunes, por eso va antes de PEN-3.
- **H1** Si el modelo conoce una clase que el test no tiene, la página falla en las curvas: `ValueError: y_true takes value in {0, 2} and pos_label is not specified`. Los nombres y las clases salen de `np.unique(y_test)`, pero `predict_proba` tiene una columna por clase del modelo. Pasa en la misma situación que E3 (clase rara y test chico), así que mientras no se arregle, la página entera falla en ese caso aunque la matriz ya esté bien. Es independiente de PEN-3.
- **H2** En la pestaña «Comparar Modelos» con tres o más clases, `comparar_modelos_roc` falla con cada modelo (`multiclass format is not supported`) y audita un `WARNING_ROC_MODELO` por modelo **en cada redibujo** de la página (visto en la prueba de PEN-2: 9 filas en una sesión corta). Incumple la regla de que redibujar no duplica auditoría, y la pantalla no explica que la comparación no existe en multiclase. *Decisión:* avisar en pantalla que no está disponible, o calcular una curva por modelo (promedio uno contra todos), que sería más trabajo.

### PEN-13 · Recomendar: modelo elegido y confirmación a la vista
Terminado; las decisiones están en DECISIONES.md. Vistos al probar PEN-5; agregada al cerrar PEN-6.
- **I1** Al recuperar un entrenamiento, «Recomendar modelo» muestra el mejor del entrenamiento aunque el menú indique el modelo elegido.
- **I2** El mensaje «seleccionado correctamente» desaparece enseguida, porque `app.py` redibuja al cambiar el menú. Otras páginas lo resuelven con `estado.guardar_aviso`.
- **I3** (visto en PEN-7) En Validar datos los mensajes de éxito tampoco se ven, aunque usan `guardar_aviso`: el redibujo de `app.py` llega después de mostrarlos.

### PEN-14 · Configuración a medio editar
Terminado; la decisión está en DECISIONES.md. Visto al planificar PEN-7 y reproducido al empezar la tarea.
- **J1** «Configurar datos» escribe el tipo, el objetivo y las predictoras en la sesión antes de confirmar. Si se sale tras «Cambiar tipo de problema», Entrenar sigue habilitado con tipo «Sin definir» y las predictoras sin confirmar.

### PEN-15 · Guardado de entrenamientos y reportes
Terminado; la decisión está en DECISIONES.md. Vistos al probar PEN-11 con el Supabase real.
- **K1** Guardar un entrenamiento de 5,4 MB (1000 filas × 163 columnas) tarda 5,5 s y Supabase corta cada consulta a los 8 s: con un dataset mayor puede fallar. *Decisión:* guardar menos, subir el límite en el servidor o avisar del tamaño. (Al medirlo, el servidor usó 2,3 s de esos 5,5.)
- **K2** Los reportes se guardan sin `id_benchmarking`, y el historial de ejecuciones con duración 0 y el nombre del objetivo en lugar del dataset. Pasa también en SQLite.
- **K3** `GUARDAR_BENCHMARKING` dice «guardados en SQLite» también con Supabase.

### PEN-16 · Auditoría repetida al configurar
Terminado. Visto al planificar PEN-14 y reproducido al empezar la tarea.
- **L1** La validación de la variable objetivo corre en cada redibujo y, con hasta 20 % de nulos, repite `ADVERTENCIA_VARIABLE_OBJETIVO_NULOS`.

### PEN-17 · Textos «localmente» y `id_entidad` vacío
Terminado; la decisión está en DECISIONES.md. Vistos al probar PEN-15 y PEN-16; agregada a pedido del desarrollador.
- **M1** «Cargar datos» dice «localmente» también con Supabase, en pantalla y en la auditoría.
- **M2** `SIN_DUPLICADOS` se audita con `id_entidad` `None` en lugar de `N/A`.
- **M3** La primera vez que se guardaba un dataset, el desplegable se cerraba y escondía la confirmación. Visto al probar la tarea.

### PEN-19 y PEN-20 · Gestión de usuarios
Agregadas a pedido del desarrollador antes de la versión 1.0.0; son una excepción a «sin agregar funcionalidades». La decisión está en DECISIONES.md. Se hicieron antes que PEN-18, para que la versión las incluya.

### PEN-18 · Cierre del proyecto
Terminado; la decisión está en DECISIONES.md. Documentación al día, versión 1.0.0 y limpieza de ramas; sin cambios de código.

## Fuera de este backlog

Nada por ahora.
