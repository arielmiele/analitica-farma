# Backlog 3: pendientes

Abierto el 21/12/2026, después de cerrar ST-1 a ST-6 ([BACKLOG_STREAMLIT.md](BACKLOG_STREAMLIT.md)).

**Objetivo:** cerrar todo lo que quedó anotado, sin agregar funcionalidades ni cambiar de tecnología. Nada queda afuera: lo que no tiene prioridad está al final, no descartado.

**Cómo se usa:** el backlog y el orden se ajustan a medida que aparecen cosas. Una tarea nueva se agrega al final con el siguiente número; si cambia el orden, se anota el motivo en la fila. Los hallazgos de origen están en «Hallazgos fuera de alcance» de [REFACTOR.md](REFACTOR.md); al cerrar una tarea se retiran de allí.

**Punto de partida:** `main` en el PR #64, 312 tests, `ruff` limpio.

## Orden y estado

| # | Tarea | Hallazgos | Depende de | Decisión | Estado |
|---|---|---|---|---|---|
| PEN-1 | README al día y limpieza de ramas | F1, F2, F3 | — | no | Terminado |
| PEN-2 | Defectos de la matriz de confusión | E2, E3 | — | no | Pendiente |
| PEN-3 | Validación cruzada correcta | B1, B2, B4, B5 | — | sí | Pendiente |
| PEN-4 | Fechas y conversión de tipos | C1 a C3, G1 | — | sí | Pendiente |
| PEN-5 | Trazabilidad de la recomendación y del entrenamiento | D1 a D4 | — | sí | Pendiente |
| PEN-6 | Imputación sin fuga | B3 | PEN-3 | sí | Pendiente |
| PEN-7 | Avisos que faltan al descartar trabajo | E1 | — | sí | Pendiente |
| PEN-8 | Pestañas y recálculo | E4 | — | sí | Pendiente |
| PEN-9 | Reporte: secciones y regeneración | G2, G3 | PEN-5 | sí | Pendiente |
| PEN-10 | Detalles de Streamlit sin fecha | E5 | — | no | Pendiente |
| PEN-11 | Despliegue | A1 a A4 | las que se decida hacer antes | sí | Pendiente |

## Detalle

Cada fila de «Hallazgos» usa el código de este documento. «Dónde» y el efecto están en REFACTOR.md.

### PEN-1 · README al día y limpieza de ramas
- **F1** La tabla de historias de usuario tiene rutas viejas (`03_Validar_Datos`, `04_Analizar_Calidad`, `visualizador.py`, que ya no existe) y marca HU11 y HU12 como planificadas.
- **F2** Revisar HU14 y HU15 (¿siguen planificadas?) y las referencias a `docs-private`. Revisar las descripciones por pantalla del README contra el menú actual.
- **F3** Hecho: se borraron las 40 ramas locales mergeadas y `feature/HU11-curvas-aprendizaje-diagnostico` (sin mergear; era `1682f06`). Quedan sin tocar las 38 ramas remotas ya mergeadas y `agents/migracion-snowflake-a-sqlite`, que tiene un worktree en `C:/dev/analitica-farma.worktrees/`. Revisarlas cuando se quiera.

### PEN-2 · Defectos de la matriz de confusión
- **E2** Con la matriz normalizada se dibujan dos barras de color.
- **E3** Una clase predicha que no está en el test agrega una fila sin nombre.

### PEN-3 · Validación cruzada correcta
- **B1** La validación cruzada y las curvas usan solo los datos de prueba (20 % por defecto). *Decisión:* usar todos los datos de entrenamiento, o mantener la prueba con un aviso.
- **B2** Las curvas de aprendizaje entrenan con las primeras filas sin mezclar; los tamaños chicos pueden tener una sola clase y fallan con `FitFailedWarning`.
- **B4** Las recomendaciones piden a la vez reducir y aumentar la complejidad del modelo.
- **B5** La métrica, los folds, los puntos, la semilla y el paralelismo de la configuración no se usan. *Decisión:* que funcionen o quitarlos de la pantalla.

### PEN-4 · Fechas y conversión de tipos
- **C1** El validador, el transformador y el entrenador leen `05/03/2024` como mes/día. Ver también la decisión de #16.
- **C2** La detección de columnas de fecha mira 5 valores al azar: el resultado cambia entre ejecuciones.
- **C3** Falsos positivos: un número en una columna llamada `mes` se toma por fecha de 1970, `99/99/9999` pasa por posible fecha, y la sugerencia de extraer variables de una fecha válida cuenta como problema.
- **G1** `corregir_tipo_datos`: a `bool` en modo automático `"False"` y `"0"` dan `True`; el modo `forzar` pierde el signo de los enteros y, a `int`, los decimales (`-5.9` pasa a `5`). Hoy no se alcanzan desde la interfaz.
- *Decisión:* formato por defecto, regla de detección, y si preguntar al usuario cuando es ambiguo.

### PEN-5 · Trazabilidad de la recomendación y del entrenamiento
- **D1** `RECOMENDACION_MODELO` y `SELECCION_MODELO` se auditan dos veces (servicio y `recomendador`), y la elección no se guarda en la base: se pierde al cerrar sesión.
- **D2** Algunas filas quedan con `usuario` `sistema` e `id_sesion` `sin_sesion` aunque hay sesión (`visualizacion`, `recomendador`).
- **D3** Un entrenamiento guardado se considera el mismo trabajo sin comparar el contenido del dataset. El benchmarking guarda `id_dataset`, que podría usarse.
- **D4** `limpiador` y `formateador` usan acciones en minúsculas, y algunas páginas ponen en `entidad` el archivo y no el módulo. *Decisión:* cambiarlo parte el historial; se puede dejar documentado.
- *Decisión:* dónde se guarda la elección del modelo y si D3 se resuelve con `id_dataset`.

### PEN-6 · Imputación sin fuga
- **B3** Los faltantes se imputan con la media de todo el dataset antes de partirlo: fuga menor entre prueba y pliegues. Imputar dentro del `Pipeline` cambia las métricas y no se compara con lo guardado. Va después de PEN-3 porque ambos tocan la preparación de datos.

### PEN-7 · Avisos que faltan al descartar trabajo
- **E1** Las correcciones de Validar y «Cambiar tipo de problema» descartan trabajo sin avisar. En ST-6 se dejó así a propósito (ver DECISIONES.md); esta tarea reabre esa decisión.

### PEN-8 · Pestañas y recálculo
- **E4** (hallazgo 14 de ST-3) Las pestañas ejecutan todo su contenido aunque no se vea, y Analizar Calidad recalcula las métricas en cada clic. Hay variables que una pestaña define para otra.

### PEN-9 · Reporte: secciones y regeneración
- **G2** El reporte anuncia las transformaciones aplicadas, pero ninguna página las guarda. *Decisión:* quitar la sección o guardarlas (sería funcionalidad nueva).
- **G3** Un reporte ya generado solo se puede rehacer si cambia algo de lo que muestra.

### PEN-10 · Detalles de Streamlit sin fecha
Hallazgos de ST-3 que no se eligieron:
- **E5a** (10) Los valores de los widgets se pierden al cambiar de página. Ya hay `persist_state` en parte; verificar qué falta.
- **E5b** (13) `init_db` corre en cada interacción; con Supabase es una consulta cada vez. `st.cache_resource`.
- **E5c** (15) Tablas, gráficos e imágenes sin `alt=`; el `page_title` global tapa el de cada página.
- **E5d** (16) `st.segmented_control`, `hide_index`, iconos Material y colores fijos en las curvas. Hay tests que buscan widgets por tipo y texto.

### PEN-11 · Despliegue
La app no está desplegada. Antes de publicar:
- **A1** Configurar `AUTH_COOKIE_KEY` y `AUTH_MODEL_KEY` nuevas (el `cookie_key` anterior se considera comprometido) y `AUTH_ADMIN_PASSWORD` si la base está vacía.
- **A2** Revisar Supabase: qué clave usa el despliegue (hoy el código documenta la `service_role`) y probar con el servidor real, que nunca se probó.
- **A3** El devcontainer arranca con CORS y XSRF desactivados, y el login no limita los intentos fallidos. *Decisión:* limitar intentos sería funcionalidad nueva.
- **A4** Inspeccionar con el desarrollador `data/datasets/*.parquet` antes de decidir qué hacer (regla de #5). Hoy está ignorado y fuera del repo, pero sigue en el historial.

## Fuera de este backlog

Nada por ahora.
