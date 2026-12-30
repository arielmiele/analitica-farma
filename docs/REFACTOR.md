# Refactor

Cuenta qué se refactoriza, por qué y qué cambió. Los criterios de aceptación de cada tarea están en los backlogs de `historico/` y en el issue correspondiente.

## Cómo explicarlo

1. Una auditoría de arquitectura encontró problemas de trazabilidad, pruebas, acoplamiento, dependencias y rigor de ML.
2. Se validó contra el código: 12 correcciones y un hallazgo adicional. Por ejemplo, la "duplicación" de `transformador.py` y `formateador.py` resultó ser funcionalidad paralela (similitud textual de 0,16 y 0,28), y los "dos caminos de autenticación" eran uno vivo y uno muerto.
3. Se convirtió en 14 issues, ordenados para tener tests primero y lo más grande al final.
4. Cada refactor se registra abajo con su resultado medible.

Punto de partida: commit `63c4aca`, el estado auditado (6 de diciembre de 2026).

## Línea base

| Métrica | Antes | Objetivo |
|---|---|---|
| Archivos `.py` / líneas | 56 / 13.811 | Menos líneas por la eliminación de código muerto |
| Líneas en páginas | 3.985 (29%) | Ninguna función de `pages/` con complejidad > 15 |
| Complejidad ciclomática | Promedio 5,9; 30 bloques en C o peor, 3 en F | Sin bloques en F |
| Tests / CI | 0 / ninguno | Al menos 20 tests y CI en verde |
| Funciones sin referencias | 28 (1.588 líneas) | 0, salvo excepciones justificadas |
| Paquetes en `requirements.txt` | 155 (24 sin importar) | Cada uno de los 15 sin explicación, quitado o justificado |
| Llamadas de auditoría con argumentos desordenados | 42 de 78 posicionales | 0, y la firma no admite el uso posicional ambiguo |
| Bloques que tragan excepciones | 14 | 0, o cada uno justificado |
| Accesos directos a `st.session_state` en páginas | 210 | 20 o menos |
| Puntos de despacho de backend | 22 | 1 |
| Módulos con más de 600 líneas | 5 | 0 |

## Plan, en orden de ejecución

Esfuerzo en días de trabajo enfocado. Total: 26,5 a 43.

La numeración de este documento es la del backlog, no la de GitHub. Para `Closes` va el número de GitHub:

| Backlog | #4 | #1 | #15 | #16 | #17 | #7 | #5 | #6 | #2 | #3 | #8 | #14 | #18 | #9 | #12 | #13 | #11 | #10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GitHub | #4 | #8 | #20 | #21 | #24 | #5 | #6 | #7 | #9 | #10 | #11 | #17 | #35 | #12 | #15 | #16 | #14 | #13 |

| Orden | Issue | Refactor | Depende de | Días | Estado |
|---|---|---|---|---|---|
| 1 | #4 | pytest, ruff y CI | — | 1,5–2 | Terminado |
| 2 | #1 | Orden de argumentos de `log_audit` | #4 | 0,5–1 | Terminado |
| 3 | #15 | Variables categóricas llegan al modelo | #4 (tras #1) | 0,5–1 | Terminado |
| 4 | #16 | Correcciones de la página Validar Datos | #4 (tras #15) | 0,5–1 | Terminado |
| 5 | #17 | Reporte PDF: interpretabilidad y datos faltantes | #4 (tras #16) | 0,5–1 | Terminado |
| 6 | #7 | Secretos y sesión | #4 | 0,5–1 | Terminado |
| 7 | #5 | Dependencias y datos fuera del repo | #4 | 1–1,5 | Terminado |
| 8 | #6 | Código muerto y funciones paralelas | #4, #5 | 1–2 | Terminado |
| 9 | #2 | Auditoría confiable | #1, #4 | 1,5–2,5 | Terminado |
| 10 | #3 | Errores explícitos | #4 (tras #2) | 1,5–2,5 | Terminado |
| 11 | #8 | Configuración central y negocio sin Streamlit | #4, #6 | 1–2 | Terminado |
| 12 | #14 | ML correcto | #4 | 2–3,5 | Terminado |
| 13 | #18 | SHAP en clasificación | #14 | 0,5–1 | Terminado |
| 14 | #9 | Estado de sesión único | #4, #6 | 1,5–2,5 | Terminado |
| 15 | #12 | Un solo punto de decisión de backend | #2, #8 | 3–5 | Terminado |
| 16 | #13 | Integridad de modelos guardados | #3, #12 | 2–3 | Terminado |
| 17 | #11 | Partir módulos grandes | #6 (tras #12) | 2,5–4 | Terminado |
| 18 | #10 | Servicios y páginas delgadas | #3, #8, #9, #14 | 4–6 | Terminado |

## Registro de refactores terminados

Al cerrar un issue se agrega una entrada, la más reciente arriba, y se actualiza su estado en la tabla.

```
### AAAA-MM-DD · #N · Título
- Qué cambió: …
- Por qué: …
- Resultado medible: métrica antes → después
- Riesgo y verificación: qué se probó y cómo
- Rompe: … (solo si altera resultados guardados o funciones públicas)
```

### 2026-12-30 · PEN-33 · La elección del modelo como una sola decisión
- Qué cambió: en Recomendar, un bloque «Decisión: qué modelo usar» con dos opciones y un solo botón; el recomendado no figura entre los otros y cambiarlo exige un motivo.
- Por qué: dos botones sueltos no dejaban ver que había que decidir, y el recomendado podía quedar registrado como «elección del usuario».
- Resultado medible: tests 599 → 600.
- Riesgo y verificación: `ruff` y `pytest`. Las acciones de auditoría no cambian.
- Rompe: no se puede usar otro modelo sin escribir el motivo.

### 2026-12-30 · PEN-32 · Fechas al entrenar, nombre del dataset y hora en UTC
- Qué cambió: Entrenar ya no ofrece «Mantener como están»; un dataset guardado se abre con su nombre, sin el ID; el entrenamiento, el reporte y las demás marcas de hora se toman en UTC y las pantallas lo dicen.
- Por qué: la opción no hacía lo que decía, el ID recortado se veía en el menú y en la bienvenida, y en una PC las horas no coincidían con las de `auditoria`.
- Resultado medible: tests 594 → 599.
- Riesgo y verificación: `ruff` y `pytest`. En Edge sobre una copia aislada (SQLite, datos sintéticos): opciones de fecha, hora en Entrenar, Evaluar y el historial, y nombre al abrir un dataset guardado.
- Rompe: desaparece la tercera opción de fechas. El nombre del PDF usa la hora UTC. Las fechas locales anteriores se muestran como estaban.

### 2026-12-30 · PEN-31 · Textos y detalles de las demás páginas
- Qué cambió: login con logo y un solo título; la bienvenida dice en qué está la sesión; Cargar con pestañas; Validar con el resumen arriba y una sola tabla de duplicados; Analizar, Configurar y Recomendar sin títulos ni datos repetidos; Explicar más plegado y en español; Reporte lista las secciones del PDF, sin ID ni «Cerrar sesión»; Predecir acorta las categorías; las interpretaciones de Evaluar son cortas.
- Por qué: había texto que repetía lo que ya se veía. Además, la tabla de grupos duplicados omitía las filas con algún valor nulo.
- Resultado medible: alto a 1366 px de ancho, con los mismos datos: Login 977 → 695, Validar 3253 → 1769, Evaluar (matriz) 1981 → 1695, Explicar 2448 → 1843. Tests 589 → 594.
- Riesgo y verificación: `ruff` y `pytest`. En Edge sobre una copia aislada (SQLite, datos sintéticos), en los dos temas, a 1366×657 y 1920×1080. La barra lateral sigue sin scroll a 657 px y cambiar de pestaña en Cargar no agrega filas en `auditoria`.
- Rompe: el archivo elegido y sin cargar se pierde al cambiar de pestaña en Cargar. El ID del reporte ya no se muestra (sigue en la base).

### 2026-12-30 · PEN-30 · Entrenar, Evaluar y Validación cruzada más cortas
- Qué cambió: resultados en pestañas en Entrenar y Validación cruzada; los datos del dataset en un renglón; Evaluar sin el gráfico de métricas ni la lista de requisitos; un solo diagnóstico de ajuste, con consejos según los resultados, y nombres legibles.
- Por qué: había que recorrer hasta 7,5 ventanas, y Validación cruzada se contradecía y repetía la brecha tres veces.
- Resultado medible: alto a 1366×657: Entrenar, de unos 2900-3000 px a 1250-1550 según la pestaña; Evaluar, de 2850-3050 a 2000-2200; Validación cruzada, de 4900 a 1250-1500. `src/ui/validacion_cruzada/`, de 1002 a 234 líneas. Tests 560 → 589.
- Riesgo y verificación: `ruff` y `pytest`. En Edge sobre una copia aislada (SQLite, datos sintéticos), las tres páginas con todas las pestañas de Entrenar y Validación cruzada, con regresión, binaria y tres clases, en los dos temas, a 1366×657 y 2560×1300. Entrenar desde la página y cambiar de pestaña no reentrena ni repite la auditoría.
- Rompe: cambia el diagnóstico de Validación cruzada: un modelo que antes salía con sobreajuste puede salir equilibrado o con subajuste. Ya no se escribe `GENERAR_RECOMENDACIONES` en `auditoria`.

### 2026-12-29 · PEN-29 · Tema propio y gráficos
- Qué cambió: colores propios en claro y oscuro, contenido de hasta 1280 px centrado y gráficos en Plotly con una paleta común. En Analizar, un boxplot en lugar de la «densidad», sin torta y con las 20 categorías más frecuentes. El ranking de Entrenar muestra arriba al primero. Los gráficos se descargan con el botón de la cámara.
- Por qué: los gráficos quedaban como recuadros blancos en el tema oscuro, con verde, rojo y azul puros, y en un monitor grande todo se estiraba.
- Resultado medible: ancho del contenido a 2560 px, de 2230 a 1280; gráficos con fondo blanco fijo, de 14 a 0; una dependencia menos (`seaborn`); tests 551 → 560.
- Riesgo y verificación: `ruff` y `pytest`. En Edge sobre copias aisladas (SQLite, CSV sintético), regresión y clasificación binaria: Analizar, Entrenar, Evaluar con sus pestañas, Validación cruzada, Recomendar, Explicar y login, repartidos entre claro y oscuro a 1366×657, 1920×960 y 2560×1300. El PDF no cambia.
- Rompe: `generar_*`, `grafico_*` y `comparar_*` devuelven figuras de Plotly, no de matplotlib.

### 2026-12-29 · PEN-28 · Barra lateral sin scroll
- Qué cambió: menú compacto, con «Mi cuenta», «Usuarios» y «Cerrar sesión» en un desplegable; 320 px de ancho; más separación en ventanas de 860 px de alto o más.
- Por qué: no entraba en una ventana de notebook y había que desplazarlo para ver los últimos pasos.
- Resultado medible: de 1135 px a entrar en 657 px; tests 547 → 551.
- Riesgo y verificación: `ruff` y `pytest`. En Edge sobre una copia aislada (SQLite, CSV sintético): sin scroll en las 11 páginas a 1366×657, y a 1920×960; tema claro y oscuro; administrador, usuario y contraseña temporal; desplegable con teclado; un nombre de archivo de dos líneas.

### 2026-12-29 · PEN-27 · Errores del recorrido de la interfaz
- Qué cambió: la heterocedasticidad se mide a lo largo de las predicciones; los identificadores de texto no se preseleccionan; Validación cruzada explica por qué su puntaje difiere; el aviso de nulos y los plurales se leen como texto normal.
- Por qué: un recorrido de todas las páginas mostró una conclusión estadística errónea, el lote usado como predictora y texto técnico a la vista.
- Resultado medible: falsos avisos de heterocedasticidad con varianza constante, de 200 de 200 a alrededor del 5 % esperado del test.
- Riesgo y verificación: cambian las predictoras sugeridas en datasets con columnas de texto casi sin repetidos. `ruff` y `pytest` (547 tests) en verde.

### 2026-12-29 · PEN-26 · Predecir con datos nuevos
- Qué cambió: página nueva (paso 11, opcional) que aplica el modelo elegido a un CSV y permite descargar las predicciones con sus observaciones. Cada entrenamiento guarda cómo se codificó cada predictora (`src/modelos/codificacion.py`).
- Por qué: no había forma de usar el modelo elegido, y repetir la codificación deduciéndola del archivo nuevo daba predicciones equivocadas sin aviso.
- Resultado medible: tests 492 → 542; 100.000 filas se predicen en 0,4 s (regresión logística, datos sintéticos).
- Riesgo y verificación: `ruff` y `pytest`. El entrenamiento no cambia. Con un CSV sintético de fechas, categorías, más de 10 categorías, sí/no y vacíos, los 8 modelos de clasificación predicen lo mismo que al entrenar. Sin cambios en el esquema de la base. No se probó contra el Supabase real.
- Rompe: los entrenamientos anteriores no sirven para predecir; hay que volver a entrenar.

### 2026-12-29 · PEN-25 · Ficha de reproducibilidad en el PDF
- Qué cambió: cada entrenamiento guarda una `ficha` (fecha UTC, semilla, pliegues, versiones y tratamiento de fechas) y el PDF suma la sección «6. Ficha de reproducibilidad» con ella, la huella de los datos, la configuración y los parámetros del modelo elegido.
- Por qué: el reporte no permitía saber con qué repetir un resultado.
- Resultado medible: tests 485 → 492.
- Riesgo y verificación: `ruff` y `pytest`. Los entrenamientos anteriores salen con «No registrado» y un aviso. Sin cambios en el esquema de la base.

### 2026-12-29 · PEN-24 · Entrenamiento reproducible
- Qué cambió: las predictoras se ordenan por nombre antes de entrenar y hay un test que entrena tres veces el catálogo completo y exige igualdad exacta.
- Por qué: el test mostró que elegir las mismas predictoras en otro orden cambiaba las métricas, aunque la app lo trata como la misma configuración.
- Resultado medible: en datos sintéticos, la diferencia de F1 macro de prueba de RandomForest por el orden pasa de 0,18 a 0; tests 483 → 485; el test nuevo tarda unos 27 s.
- Riesgo y verificación: el test fallaba antes de corregir, en clasificación y en regresión. A mano, entre procesos distintos, el resultado también fue idéntico. `ruff` y `pytest` en verde.
- Rompe: al repetir un entrenamiento anterior, algunas métricas pueden diferir de las guardadas.

### 2026-12-29 · PEN-23 · Criterio para elegir el mejor modelo
- Qué cambió: los modelos se ordenan por validación cruzada con la métrica elegida al entrenar (`src/modelos/criterios.py`), y Entrenar, Evaluar, Recomendar, el historial y el PDF dicen con qué se eligió. Recomendar ofrece cuatro criterios en clasificación y tres en regresión, todos por validación cruzada. Las métricas de prueba pasan a macro. Un modelo sin puntaje va al final y se avisa. En el gráfico de Entrenar, precision y recall arrancan de mayor a menor. En el PDF, una fila al borde de la página ya no se parte en dos.
- Por qué: accuracy premia a un modelo que ignora la clase minoritaria, y elegir con los datos de prueba infla la métrica informada. Había criterios que daban siempre el mismo orden y justificaciones que no correspondían a promedios ponderados.
- Resultado medible: en 30 casos sintéticos desbalanceados, lo que la prueba exagera el F1 macro del elegido baja de 0,07 a 0,01, con la misma calidad real; el tiempo de entrenar no cambia (14,2 → 14,5 s de validación cruzada con 3000 filas); tests 464 → 483.
- Riesgo y verificación: un entrenamiento hecho con el código anterior (binaria y regresión) se abre en Entrenar, Evaluar, Recomendar y el PDF con su ganador y sus rótulos; también el caso de una clase con una sola fila. `ruff` y `pytest` en verde. No se probó contra el Supabase real.
- Rompe: el orden, el mejor modelo y las métricas de clasificación no se comparan con los de entrenamientos anteriores.

### 2026-12-29 · PEN-22 · Clave de Supabase del despliegue
- Qué cambió: `DECISIONES.md` deja de tener como pendiente qué clave usa el despliegue: es la clave secreta (`sb_secret_...`).
- Por qué: la app ya está publicada y el documento decía que no había despliegue.
- Resultado medible: hechos de Supabase por verificar 1 → 0.
- Riesgo y verificación: solo documentación; confirmado por el desarrollador en Community Cloud. `ruff` y `pytest` (464 tests) en verde.

### 2026-12-28 · PEN-21 · `.gitignore` reducido
- Qué cambió: se quitaron la plantilla de Visual Studio para .NET y las reglas repetidas; se agregó `.claude/settings.local.json`.
- Por qué: casi nada de la plantilla aplicaba, reglas como `[Bb]in/` o `[Ll]ogs/` podían ocultar un archivo nuevo sin aviso y la configuración local de Claude solo la ignoraba git en una máquina.
- Resultado medible: de unas 450 líneas a las de los archivos que el proyecto usa; la lista de archivos ignorados en la copia de trabajo es la misma.
- Riesgo y verificación: ningún archivo versionado cae en una regla; `ruff` y `pytest` (464 tests) en verde.

### 2026-12-28 · PEN-18 · Cierre del proyecto
- Qué cambió: README reescrito corto; CLAUDE.md y ARQUITECTURA.md describen un proyecto cerrado, con sus límites conocidos y la gestión de usuarios (PEN-19 y PEN-20); los tres backlogs pasan a `historico/`. Después del merge: versión 1.0.0, ramas mergeadas borradas y borrado automático al mergear.
- Por qué: la documentación hablaba de un trabajo en curso y el README, en un repositorio público, anunciaba cosas que no existen (validación de unidades). Se publica después de PEN-20 para que la versión incluya la gestión de usuarios.
- Resultado medible: README 566 → 130 líneas; documentos sueltos en `docs/` 6 → 3.
- Riesgo y verificación: sin cambios de código. `ruff` y `pytest`; enlaces relativos de los `.md` y rutas citadas en el README comprobados.

### 2026-12-28 · PEN-20 · Página «Usuarios»
- Qué cambió: el administrador crea cuentas, las activa o desactiva, cambia su rol y restablece su contraseña. La contraseña temporal se muestra una sola vez y no queda guardada. Además, abrir `/mi_cuenta` o `/usuarios` sin sesión lleva al login, como las demás direcciones.
- Por qué: segunda parte de la gestión de usuarios; hasta ahora solo existía el administrador inicial.
- Resultado medible: tests 431 → 464.
- Riesgo y verificación: el permiso se comprueba en el servicio y contra la base; los tests cubren a un usuario común, a un administrador desactivado y a quien perdió el rol con la sesión abierta. Recorrido en Edge sobre una copia: crear, entrar con la temporal, cambiarla, desactivar, reactivar y restablecer. No se probó contra el Supabase real.

### 2026-12-28 · PEN-19 · Cambiar la contraseña
- Qué cambió: página «Mi cuenta» para cambiar la contraseña (actual, nueva y repetida; 12 caracteres como mínimo). Si la contraseña es temporal, no se puede hacer otra cosa hasta cambiarla.
- Por qué: primera parte de la gestión de usuarios; la contraseña temporal de PEN-20 necesita poder cambiarse.
- Resultado medible: tests 420 → 431.
- Riesgo y verificación: tests con datos sintéticos y recorrido en Edge sobre una copia, con una base anterior sin la columna. En Supabase la columna tiene que existir antes del merge o falla el login.

### 2026-12-28 · PEN-17 · Textos «localmente», `id_entidad` vacío y desplegables que se cerraban
- Qué cambió: «Cargar datos» y el login ya no dicen «local»; las 6 llamadas de auditoría de `limpiador` y `formateador` usan `id_entidad` `N/A`; en «Cargar datos» los avisos van en un contenedor fijo.
- Por qué: con Supabase los textos eran falsos, en pantalla y en la auditoría, y `None` no seguía el contrato (M1, M2). Al irse los avisos de la carga, lo de abajo cambiaba de lugar y el desplegable de guardar se cerraba, escondiendo su confirmación (M3).
- Resultado medible: textos de `pages/` que anuncian almacenamiento local, todos → 0; llamadas con `id_entidad=None`, 6 → 0; tests 415 → 420.
- Riesgo y verificación: `ruff` y `pytest`; en Edge sobre una copia aislada (SQLite, CSV sintético): login, cargar, guardar, abrir lo guardado y eliminar, revisando pantalla y auditoría; la confirmación del primer guardado se ve. Se retiró el hallazgo de `pytest tests/test_ml_correcto.py` solo (caída `0x80000003` en Windows, visto en PEN-3): no se reprodujo en 8 corridas, ni en 3 sobre el código anterior a PEN-15; no se conoce la causa.

### 2026-12-28 · PEN-16 · Auditoría repetida al configurar
- Qué cambió: la advertencia de nulos en el objetivo (y el error de esa validación) se audita una vez por objetivo mientras no cambien los datos; `validador` recibe un `es_nuevo(evento)` y el estado recuerda lo ya auditado.
- Por qué: la página valida en cada redibujo y cada uno dejaba una fila en una tabla de solo altas; confirmar dejaba dos (L1).
- Resultado medible: primer dibujo y tres redibujos, 4 filas → 1; confirmar, 2 filas más → 0; tests 410 → 415.
- Riesgo y verificación: `ruff` y `pytest`; recorrido en Edge sobre una copia aislada (SQLite, CSV sintético con nulos): elegir objetivo, quitar una predictora, confirmar, salir y volver, cambiar de objetivo y volver a cargar los datos, contando las filas tras cada paso.

### 2026-12-28 · PEN-15 · Guardado de entrenamientos y reportes
- Qué cambió: el mejor modelo se guarda una vez, Supabase devuelve solo el id y el reporte no copia datos ni modelos. Si el guardado falla, el entrenamiento sigue en la sesión con un aviso. Explicar usa el entrenamiento de la sesión. Los reportes guardan `id_benchmarking`; el historial, el archivo y la duración. La auditoría del guardado ya no nombra SQLite.
- Por qué: un entrenamiento grande podía superar el corte de 8 s de Supabase y perderse, y no se sabía a qué entrenamiento correspondía cada reporte (K1 a K3). Explicar leía el último entrenamiento de la base aunque el de la sesión fuera otro.
- Resultado medible: con RandomForest como mejor modelo (regresión, 1000 × 20), 6,4 → 3,5 MB (calculado sobre la medición anterior al cambio); tests 403 → 410.
- Riesgo y verificación: `ruff` y `pytest`; recorrido en Edge sobre una copia aislada (SQLite, CSV sintéticos de 400 filas): regresión y clasificación hasta el reporte, un entrenamiento guardado con el código anterior, y un guardado que falla a propósito. La petición a Supabase se probó con un servidor falso, no con el real.
- Rompe: desaparece `entrenador.cargar_modelo_entrenado`; `guardar_reporte_local` recibe `id_benchmarking` en lugar de `id_modelo`.

### 2026-12-27 · PEN-14 · Configuración a medio editar
- Qué cambió: Configurar edita un borrador y la configuración vigente solo cambia al confirmar. Si el borrador difiere, la página lo avisa, dice cuál sigue vigente y permite descartarlo.
- Por qué: salir sin confirmar dejaba Entrenar habilitado con lo editado, hasta con tipo «Sin definir» o sin predictoras (J1).
- Resultado medible: ediciones sin confirmar que llegaban a Entrenar, 5 → 0; tests 391 → 403.
- Riesgo y verificación: `ruff` y `pytest`; recorrido en Edge sobre una copia aislada con datos sintéticos: confirmar, entrenar, editar, salir, volver, descartar y confirmar otra configuración.

### 2026-12-27 · PEN-13 · Recomendar: modelo elegido y confirmación a la vista
- Qué cambió: los avisos que una página acaba de mostrar vuelven a mostrarse cuando `app.py` redibuja porque cambió el menú; Recomendar usa ese mecanismo para sus confirmaciones, debajo del botón, y dice arriba cuál es el modelo elegido y con qué criterio.
- Por qué: los éxitos de Validar, de Recomendar y el aviso de Analizar calidad se borraban antes de leerse, y con un entrenamiento recuperado la página mostraba otro modelo que el menú (I1 a I3).
- Resultado medible: tests 386 → 391.
- Riesgo y verificación: `ruff` y `pytest`; recorrido en navegador sobre una copia aislada y con datos sintéticos, de la carga al reporte, incluido volver a entrar y recuperar la elección, sin excepciones.

### 2026-12-27 · PEN-11 · Despliegue
- Qué cambió: se borra `.devcontainer/`; CI y `ruff` solo con Python 3.13; `schema_supabase.sql` activa RLS en las 9 tablas; los textos nombran la clave `sb_secret_...`; el login ya no dice que valida contra la base local; el README explica cómo publicar. En el proyecto de Supabase se creó `selecciones_modelo`, que faltaba.
- Por qué: el código nuevo no se había probado con el servidor real y sin esa tabla no se podía guardar el modelo elegido (A1 a A4).
- Resultado medible: tests 385 → 386.
- Riesgo y verificación: `ruff` y `pytest`; recorrido del desarrollador en una copia aislada contra el Supabase real, con dos CSV sintéticos (300 × 6 y 1000 × 163). Revisado en la base y en los logs: datasets, entrenamiento, elección, recuperación tras volver a entrar y reportes se guardaron, sin `ERROR_*` en auditoría ni rechazos del servidor durante el recorrido.

### 2026-12-27 · PEN-10 · Detalles de Streamlit sin fecha
- Qué cambió: los selectores de análisis se conservan al cambiar de página; `init_db` corre una vez por proceso; tablas, gráficos e imágenes llevan `alt=`; la pestaña del navegador toma el título de la página; iconos Material, `st.segmented_control` para el orden del ranking, tablas sin índice donde no dice nada y curvas de aprendizaje con la paleta de los demás gráficos.
- Por qué: quedaban de ST-3 (hallazgos 10, 13, 15 y 16).
- Resultado medible: tests 383 → 385.
- Riesgo y verificación: `ruff` y `pytest`; recorrido en navegador sobre una copia aislada y con datos sintéticos, en tema claro y oscuro, sin excepciones.

### 2026-12-27 · PEN-9 · Reporte: secciones y regeneración
- Qué cambió: el resumen de calidad descarta un reporte generado antes; botón «Volver a generar el reporte»; la introducción de la página ya no anuncia transformaciones.
- Por qué: el PDF podía quedar sin la sección de calidad sin forma de rehacerlo, y se prometía una sección que no existe (G2, G3).
- Resultado medible: tests 380 → 383.
- Riesgo y verificación: `ruff` y `pytest`; en navegador, sobre una copia aislada y con datos sintéticos, se descargaron los PDF antes y después de visitar Analizar calidad, se regeneró (una sola fila de auditoría) y se navegó sin filas nuevas. El paso 9 (Explicar) no se recorrió.

### 2026-12-27 · PEN-8 · Pestañas y recálculo
- **Qué cambió:** el resumen de calidad se calcula una vez por dataset (`services/calidad`), y Calidad, Evaluar y Explicar dibujan solo la pestaña visible (`ui/pestanas`). Las vistas de Calidad se movieron de la página a `ui/calidad`, sin variables compartidas entre pestañas.
- **Por qué:** cada clic repetía todo, se viera o no, y un error al resumir la calidad se auditaba de nuevo en cada redibujo.
- **Resultado medible** (datos sintéticos, mediana por redibujo, según la pestaña): Calidad con 303.000 filas 4,93 s → 0,02 a 0,57 s; con 50.500, 0,98 s → 0,02 a 0,17 s; Evaluar binaria 1,39 s → 0,53 a 0,77 s; regresión 3,22 s → 0,82 a 1,71 s; gráficos de Explicar con tres clases 1,69 s → 0,74 s. `03_Analizar_Calidad` 261 → 60 líneas; tests 370 → 380.
- **Riesgo y verificación:** `ruff` y `pytest` en verde. Verificación manual en Edge sobre copias aisladas (SQLite, CSV sintético de 243 filas): todas las pestañas en binaria, multiclase, regresión y Explicar con tres clases; ir y volver, cambiar de modelo y de dataset; el PDF incluye la calidad; cambiar de pestaña no agrega filas a `auditoria`.

### 2026-12-27 · PEN-7 · Avisos que faltan al descartar trabajo
- **Qué cambió:** en Validar datos, las correcciones de tipos y la extracción de variables abren un diálogo que dice qué se descarta, y el de eliminar duplicados agrega esa lista. Solo aparece si hay algo hecho después de validar. El diálogo se separó del botón (`ui/confirmacion.confirmar_accion`) para usarlo desde un `st.form`.
- **Por qué:** modificar los datos borraba la configuración y los modelos sin avisar.
- **Resultado medible:** acciones que descartan trabajo sin decirlo, 3 → 0; tests 362 → 370.
- **Riesgo y verificación:** `ruff` y `pytest` en verde. Verificación manual en Edge sobre una copia aislada (SQLite, CSV sintético de 64 filas): las tres acciones con y sin trabajo hecho; cancelar, cerrar con la X y confirmar; el formulario conserva lo elegido al cancelar.

### 2026-12-27 · PEN-6 · Imputación sin fuga
- **Qué cambió:** los faltantes se completan dentro del `Pipeline` de cada modelo (`SimpleImputer` con la media) y ya no en `preparar_datos_para_ml`, que ahora también trata los infinitos y descarta las columnas vacías. SHAP explica con faltantes y los muestra en gris, por delante de los demás puntos (la librería los deja tapados). Si ninguna predictora tiene valores, Entrenar lo dice y no guarda nada.
- **Por qué:** la media salía de todo el dataset, incluida la prueba y el pliegue que se evalúa. Además, los infinitos se convertían en faltantes después de completarlos: uno solo hacía fallar 6 de los 8 modelos de clasificación.
- **Resultado medible:** ajustes de la imputación con filas de prueba o del pliegue evaluado, todos → 0; modelos que fallan con un infinito en los datos, 6 de 8 → 0; tests 353 → 362.
- **Riesgo y verificación:** `ruff` y `pytest` en verde. Verificación manual en Edge sobre copias aisladas (SQLite, CSV sintético de 240 filas con faltantes, un infinito y una columna vacía): clasificación hasta el reporte, regresión hasta la explicación, volver a entrar y recuperar el entrenamiento, y un entrenamiento hecho con el código anterior, que se evalúa y pide volver a entrenar para explicarlo. Sin filas `ERROR_*` fuera de ese caso y del de las predictoras vacías.
- **Rompe:** con faltantes, las métricas no se comparan con las anteriores; `preparar_datos_para_ml` devuelve los faltantes como `NaN` y `preparar_datos` ya no quita columnas.

### 2026-12-26 · PEN-5 · Trazabilidad de la recomendación y del entrenamiento
- Qué cambió: la recomendación y la elección se auditan una sola vez, en `services/recomendacion`; la elección se guarda en `selecciones_modelo` y vuelve con el entrenamiento; las funciones de carga, análisis, evaluación y reporte que auditan reciben usuario y sesión; el entrenamiento guarda `huella_origen`; acciones en mayúsculas y `entidad="carga_datos"` en la carga.
- Por qué: filas duplicadas o sin autor, la elección se perdía al cerrar sesión y con otro CSV se recuperaba un entrenamiento ajeno.
- Resultado medible: una fila por recomendación y por elección (antes dos); en un recorrido completo, filas `sistema` solo antes del login; tests 344 → 353.
- Riesgo y verificación: recorrido en copia aislada con CSV sintético: elegir un modelo, volver a entrar y recuperarlo con su entrenamiento, y comprobar que con otro CSV de las mismas columnas no se recupera. Un test impide volver a auditar con usuario fijo o sin sesión.
- Rompe: los entrenamientos guardados antes no se recuperan; Supabase necesita la tabla nueva.

### 2026-12-26 · PEN-4 · Fechas y conversión de tipos
- **Qué cambió:** `src/datos/fechas.py` es la única lectura de fechas (validador, transformador y preprocesamiento). La detección usa todos los valores; Validar avisa las columnas que casi son de fechas y el formato de las ambiguas, y las sugerencias ya no cuentan como problema. Se borraron `es_posible_fecha` y las conversiones sin uso de `corregir_tipo_datos`.
- **Por qué:** `05/03/2024` se leía como 3 de mayo y `25/03/2024` quedaba vacía sin aviso; la detección cambiaba entre ejecuciones; un número en una columna `mes` pasaba por fecha de 1970.
- **Resultado medible:** formas de leer una fecha 4 → 1; tests 346 → 344 (salen los de las funciones borradas, entran los de fechas).
- **Riesgo y verificación:** `ruff` y `pytest` en verde. Verificación manual en Edge sobre una copia aislada (SQLite, CSV sintético de 300 filas): aviso de casi fecha y de ambigüedad, columna `mes` sin advertencia, entrenamiento desde texto y desde columna convertida sin fechas vacías, reporte generado y sin filas `ERROR_*`.
- **Rompe:** las variables de fecha de datos día/mes; `corregir_tipo_datos` ya no admite `int`, `str`, `bool` ni `metodo`.

### 2026-12-26 · PEN-3 · Validación cruzada correcta
- **Qué cambió:** el benchmarking guarda `X_train` e `y_train`, y la validación cruzada y las curvas los usan (`validacion_cruzada.datos_para_validar`). Las curvas mezclan las filas y descartan los tamaños sin valor. Folds y puntos llegan al cálculo; se quitaron métrica, semilla y procesamiento. Con sobreajuste y subajuste a la vez solo se dan los consejos del primero. «Información de datos» muestra con qué datos se validó y su tamaño (antes, siempre `N/A`).
- **Por qué:** el diagnóstico salía del 20 % de prueba, los tamaños chicos podían tener una sola clase, los controles no hacían nada y los consejos se contradecían.
- **Resultado medible:** tests 338 → 346; controles sin efecto 5 → 0.
- **Riesgo y verificación:** `ruff` y `pytest` en verde. Verificación manual en Edge sobre una copia aislada (SQLite, CSV sintético de 300 filas ordenado por clase): validación con 240 filas de entrenamiento, 5 y 7 folds, aviso con un entrenamiento sin `X_train`, reporte generado y sin filas `ERROR_*`.
- **Rompe:** los puntajes de validación cruzada y las curvas no se comparan con los anteriores; `configurar_validacion` pide los resultados del benchmarking.

### 2026-12-26 · PEN-12 · Curvas ROC y Precision-Recall
- **Qué cambió:** las curvas usan las clases del modelo (`classes_`) y cada una su columna de probabilidad (`evaluador.posiciones_con_curva`). Si el test no tiene una clase, se nombra en pantalla; si no hay nada que trazar, se avisa en lugar del gráfico. En multiclase cada clase se dibuja una sola vez y «Comparar Modelos» avisa que solo existe en binaria. Desaparece el parámetro `multi_clase`.
- **Por qué:** con una clase ausente del test la página fallaba o, sin avisar, mostraba curvas de la columna equivocada; en multiclase la leyenda repetía cada clase y la comparación auditaba `WARNING_ROC_MODELO` en cada redibujo.
- **Resultado medible:** tests 320 → 338; curvas por clase en multiclase 2 → 1.
- **Riesgo y verificación:** `ruff` y `pytest` en verde. Verificación manual en Edge sobre una copia aislada (SQLite, CSV sintéticos): multiclase con una clase de una fila ausente del test, y binario completo hasta el reporte, sin filas `ERROR_*` ni `WARNING_ROC_*`.
- **Rompe:** `generar_curva_roc` y `generar_curva_precision_recall` piden `etiquetas`; `calcular_curvas_roc_completas` espera las etiquetas del modelo, no nombres.

### 2026-12-21 · PEN-2 · Defectos de la matriz de confusión
- **Qué cambió:** la matriz dibuja una sola barra de color, con su etiqueta. El gráfico, los conteos del texto y los nombres usan las mismas etiquetas, que incluyen las clases que el modelo predice aunque no estén en el test (`etiquetas_matriz` y `nombres_matriz` en `services/evaluacion.datos_de_prueba`; parámetro `etiquetas` en `generar_matriz_confusion` y `calcular_matriz_confusion_detallada`).
- **Por qué:** con una clase predicha ausente del test, el gráfico salía como figura de error, se auditaba `ERROR_MATRIZ_CONFUSION` y el texto fallaba con `IndexError`; con la ausente en el medio, los nombres habrían quedado corridos.
- **Resultado medible:** ejes de la figura 3 → 2; tests 312 → 320.
- **Riesgo y verificación:** `ruff` y `pytest` en verde. Recorrido en Edge sobre una copia aislada (SQLite, CSV sintético de 400 filas y tres clases): una sola barra de color con y sin normalizar, clases con su nombre y sin filas de auditoría nuevas al redibujar la matriz. El caso de la clase ausente del test no se puede producir desde la interfaz (la partición es estratificada) y se cubre con tests; en ese caso las curvas ROC y Precision-Recall siguen fallando (PEN-12 en el backlog).

### 2026-12-21 · PEN-1 · README al día y limpieza de ramas
- **Qué cambió:** el README cita las rutas y módulos que existen (`02_Validar_Datos`, `graficos_*`, `validacion_cruzada`), marca HU11 y HU12 como implementadas y HU14 y HU15 como pendientes (la 15, con avance parcial), y deja de prometer SSO, archivos de log, exportación de calidad y reporte en CSV. El árbol del proyecto agrega `database/`, `services/`, `tests/` y `docs/`. Se borraron 40 ramas locales mergeadas y una sin mergear (`feature/HU11-curvas-aprendizaje-diagnostico`, `1682f06`, recuperable con `git branch <nombre> 1682f06` mientras viva el reflog).
- **Por qué:** el README es lo primero que ve quien abre el repositorio público y describía el proyecto anterior al refactor.
- **Resultado medible:** rutas distintas citadas que no existen o no están versionadas, 5 → 0; ramas locales, 44 → 3.
- **Riesgo y verificación:** solo documentación. Se comprobó cada ruta citada contra el árbol y se buscaron las palabras viejas (`visualizador`, `SSO`, `logs/`, `docs-private`). `ruff` y `pytest` en verde.
- Sin cambios en el código ni en las ramas remotas.

### 2026-12-21 · ST-6 · Aplicar el nuevo flujo
- **Qué cambió:** el flujo guiado elegido en ST-4, en seis etapas (issue #48). A (#56): textos, nombres y botones coherentes. B (#57): Explicar y Validación cruzada guardan su resultado y no se pierde al navegar. C (#58): menú propio con progreso fiable (`src/state/flujo.py`, `src/ui/menu.py`), bienvenida y direcciones internas sin sesión que llevan al login. D (#59): encabezado y pie de cada paso, pasos bloqueados, «Continuar» en el menú, Entrenar con la configuración confirmada. P (#60): barra de progreso en Entrenar, Validación cruzada y Explicar (`src/ui/progreso.py`). E (#61): diálogo antes de cargar otro dataset o confirmar otra configuración, solo si hay trabajo que descartar. F (#62): la interpretación de la matriz de confusión usa conteos y las clases salen con su nombre.
- **Por qué:** en el recorrido de ST-4 no se veía el paso siguiente, el progreso iba atrasado y se perdía trabajo sin avisar.
- **Resultado medible:** los 15 problemas de flujo de ST-4 atendidos; 312 tests (270 al cerrar ST-5); recargar una pantalla interna sin sesión, de «Page not found» a login.
- **Riesgo y verificación:** `ruff` y `pytest` en verde en cada etapa; recorrido completo en Edge sobre una copia aislada (SQLite, CSV sintético de 700 filas) al terminar cada etapa y otra vez al cerrar, con la verificación manual de abajo.
- Rompe: se dejan de auditar `EDA_NO_DATOS` y `NAVEGACION`; el entrenamiento guardado solo se recupera si coincide el objetivo, el tipo y las predictoras; la sesión no se conserva al recargar el navegador (decisión #7).

### 2026-12-20 · ST-4 · Revisión del flujo de usuario
- **Qué cambió:** mapa del flujo, 15 problemas priorizados y maquetas en `BACKLOG_STREAMLIT.md`; se elige el flujo guiado.
- **Por qué:** decidir cuánto cambiar en ST-6 habiendo visto la app funcionando.
- **Resultado medible:** 15 problemas de flujo (6 de prioridad alta).
- **Riesgo y verificación:** sin cambios de código; recorrido en Edge sobre una copia aislada, con SQLite y datos sintéticos.

### 2026-12-19 · ST-5 (tanda C) · Confirmar antes de borrar y límite real de carga
- **Qué cambió:** borrar un dataset guardado o las filas duplicadas pide confirmación y dice qué se borra; «Gestionar duplicados» pasa a «Eliminar duplicados»; el límite de carga es 200 MB en `.streamlit/config.toml`, ahora versionado.
- **Por qué:** hallazgos 6 y 7 de ST-3.
- **Resultado medible:** 4 tests nuevos (270 en total); borrados sin confirmar, 2 → 0.
- **Riesgo y verificación:** `ruff` y `pytest` en verde. El desarrollador verificó a mano la tanda, incluido lo que `AppTest` no cubre (cerrar el diálogo con la X o Escape y el límite de 200 MB).

### 2026-12-19 · ST-5 (tanda B) · La auditoría cuenta acciones, no redibujos
- **Qué cambió:** los accesos y avisos de una página se auditan una vez por sesión; el resultado de la validación, al validar; el inicio de la validación cruzada, al pulsar el botón; el login fallido, una vez por intento. Los mensajes de carga y calidad sobreviven al `st.rerun()` y la carga del CSV ya no usa caché.
- **Por qué:** hallazgos 2, 5 y 8 de ST-3.
- **Resultado medible:** 8 tests nuevos (266 en total).
- **Riesgo y verificación:** `ruff` y `pytest` en verde. La carga de un CSV quedó sin test en esta tanda; se agregó en la C.
- Rompe: hay muchas menos filas en `auditoria`; `INICIO_ANALISIS_VALIDACION_CRUZADA` guarda el nombre del modelo en `id_entidad` (antes, el modelo entero).

### 2026-12-19 · ST-5 (tanda A) · Se respeta lo que elige el usuario
- **Qué cambió:** Entrenar usa el tipo de problema configurado; el modelo elegido llega a Explicar, Reporte y barra lateral; el reporte y la explicación viejos se descartan; Configurar y los controles conservan su valor.
- **Por qué:** hallazgos 1, 3, 4, 9 y 12 de ST-3.
- **Resultado medible:** 10 tests nuevos (258 en total).
- **Riesgo y verificación:** `ruff` y `pytest` en verde; prueba manual del desarrollador antes de publicar.
- Rompe: el reporte puede mostrar un modelo distinto del recomendado, con el criterio «elección del usuario».

### 2026-12-19 · ST-3 · Revisión técnica con las skills
- **Qué cambió:** lista priorizada de 16 hallazgos en `BACKLOG_STREAMLIT.md`; para ST-5 se eligieron del 1 al 9 y el 12.
- **Por qué:** elegir las mejoras con el costo y el riesgo a la vista.
- **Resultado medible:** 10 hallazgos elegidos; uno nuevo fuera de alcance (la validación cruzada usa solo datos de prueba).
- **Riesgo y verificación:** sin cambios de código; hallazgos confirmados por lectura, sin levantar la app.

### 2026-12-19 · ST-2 · Skills de Streamlit
- **Qué cambió:** skills oficiales instaladas para el usuario; el README explica cómo.
- **Por qué:** ST-3 y ST-4 revisan la app contra ellas.
- **Resultado medible:** desde el repo, la skill encuentra la documentación del Streamlit 1.68.0 del `.venv`.
- **Riesgo y verificación:** sin cambios de código; la skill aparece en Claude Code y su script de búsqueda responde.

### 2026-12-19 · ST-1 · Streamlit 1.68.0
- **Qué cambió:** Streamlit 1.46.0 → 1.68.0; `use_container_width` reemplazado por `width`; dos tests ajustados (`AppTest` llama `image` a lo que antes llamaba `imgs`).
- **Por qué:** versión atrasada y sin las skills oficiales, que vienen en el paquete desde la 1.57.
- **Resultado medible:** usos de `use_container_width` 56 → 0; 248 tests en verde.
- **Riesgo y verificación:** login y aspecto. `ruff` y `pytest` en Python 3.13; recorrido en navegador con datos sintéticos (login, clave errónea, las páginas, logout y recarga), sin avisos de obsolescencia; más prueba manual.

### 2026-12-18 · #10 · Servicios y páginas delgadas
- **Qué cambió:** nueva capa `src/services/` (entrenamiento, evaluación, recomendación, sesión); las páginas 05, 06 y 08 quedan como orquestadoras, con las vistas en `src/ui/` y el cálculo en `src/modelos/`. Sin `st.cache_data` en el entrenamiento ni `trigger_key`.
- **Por qué:** las páginas mezclaban interfaz, cálculo y auditoría, y no se podían probar ni explicar.
- **Resultado medible:** 05 pasa de 752 a 36 líneas, 06 de 1008 a 37 y 08 de 497 a 31; la complejidad máxima de `ruff` baja de 69 a no superar 15, sin excepciones en `pages/` para esas tres. `radon` en `pages/` no informa nada peor que B.
- **Corregido además:** benchmarkings guardados siempre como usuario 1 y recuperados de cualquiera; gráficos con predicciones inventadas cuando el modelo no cargaba; modelos cargados en cada redibujado de Explicar; progreso simulado.
- **Riesgo y verificación:** tests de cada servicio y de las páginas con datos sintéticos, más prueba manual por etapa.
- **Rompe:** desaparece «Forzar nuevo entrenamiento»; los benchmarkings anteriores solo los ve el usuario 1; los gráficos ya no registran eventos `*_OK`.

### 2026-12-18 · #11 · Partir módulos grandes
- **Qué cambió:** `visualizador` se dividió en `graficos_clasificacion`, `graficos_regresion`, `estilo_graficos` e `interpretaciones`; de `entrenador` salió `preprocesamiento`; el reporte quedó en `generador` (arma y guarda), `secciones` y `pdf`. Tests nuevos para las métricas, las interpretaciones y los gráficos.
- **Por qué:** dos módulos superaban las 600 líneas y el reporte era una sola función de complejidad 46, excluida del control.
- **Resultado medible:** ningún módulo de `src/` supera 600 líneas (el mayor, `entrenador`, pasó de 788 a 551; `generador`, de 554 a 83). Tres excepciones menos en `ruff`.
- **Riesgo y verificación:** un `import` perdido o un cambio en el PDF. Los PDF de cinco casos sintéticos salen idénticos a los de antes, byte a byte salvo los metadatos; `ruff` y la suite pasan.
- **Rompe:** quien importe `src.modelos.visualizador`, que ya no existe.
- **Ajuste visual aparte:** a pedido, las figuras de matplotlib ya no ocupan todo el ancho; `src/ui/graficos.py` las muestra según su tamaño.

### 2026-12-18 · #13 · Integridad de los modelos guardados
- Qué cambió: cada modelo se guarda firmado (HMAC-SHA256 con `model_key`) y con sus metadatos; la firma se comprueba antes de `joblib.load`; se llena `benchmarking_modelos.id_dataset`.
- Por qué: un contenido alterado en la base se habría ejecutado al cargarlo (H7).
- Resultado medible: ningún camino llama a `joblib.load` sin firma válida.
- Riesgo y verificación: tests con modelo alterado, sin firma, con otra clave y sin clave; checklist manual.
- Rompe: hace falta `model_key` para arrancar; los modelos guardados antes no se cargan y hay que volver a entrenar.

### 2026-12-18 · #12 · Un solo punto de decisión de backend
- Qué cambió: `backend.elegir` es el único que consulta el backend; `sqlite_conn.conexion` abre, confirma y cierra; la lista de benchmarkings pasa del evaluador a la capa de datos; todas las fechas se guardan en UTC; lo que se envía a Supabase se convierte antes a JSON.
- Por qué: la decisión estaba repetida (H5) y el evaluador leía siempre SQLite.
- Resultado medible: de 17 preguntas por el backend en 7 módulos queda 1; de 18 aperturas de conexión a mano, ninguna.
- Riesgo y verificación: tests de esquemas, de las operaciones en SQLite y sobre un doble de Supabase; checklist manual en SQLite. **Supabase real no se probó.**
- Rompe: las filas nuevas tienen la fecha en UTC (las viejas, hora local) y las pantallas la muestran así.

### 2026-12-18 · #9 · Estado de sesión único
- Qué cambió: las claves de negocio están en `src/state/estado.py`; desaparece `predictores` y las claves de solo escritura; `SessionManager` queda con la autenticación. Cambiar datos, configuración, modelos o usuario descarta lo que deja de valer. Entrenar ya no repite el registro del entrenamiento en cada recarga y la auditoría de la configuración guarda el usuario real.
- Por qué: cerrar sesión no borraba datos ni modelos, y un dataset nuevo conservaba los resultados del anterior.
- Resultado medible: de 244 accesos directos a `st.session_state` en `pages/`, más 142 lecturas y escrituras por cadena, quedan 5 directos y ninguna por cadena.
- Riesgo y verificación: tests de reinicio, de cierre de sesión y de entrenamiento; checklist manual.
- Rompe: cargar o corregir datos obliga a validar, configurar y entrenar de nuevo; cerrar sesión limpia todo.

### 2026-12-18 · #18 · SHAP en clasificación
- Qué cambió: en clasificación se explica `predict_proba`, igual para todos los algoritmos, con una muestra de hasta 500 filas. Binaria detalla la clase minoritaria y multiclase tiene una pestaña por clase; la pantalla y el reporte dicen qué se explica. El gráfico recibe las filas explicadas.
- Por qué: fallaba con la mayoría de los modelos, y sin eso no se podía completar la verificación manual.
- Resultado medible: combinaciones de modelo y cantidad de clases que se explican 2 → 16 de 16; tests 158 → 187.
- Riesgo y verificación: un test por cada modelo en binaria y multiclase, y la página 09 ejecutada en ambos casos.
- Además: «Cambiar tipo de problema», en Configurar Datos, ya no rompe la barra lateral (detectado en la prueba manual). Recomendar por F1-Score ya no falla, y la tabla de tipos de Analizar Calidad no escribe un error en la consola.
- Rompe: en clasificación las importancias se miden en probabilidad, así que no se comparan con las anteriores de regresión logística y GradientBoosting binario; cambia la firma de `mostrar_grafico_importancias`.

### 2026-12-18 · #14 · ML correcto
- Qué cambió: el escalado va dentro de cada modelo y se ajusta en cada pliegue; la partición de clasificación es estratificada y avisa cuando no puede; la métrica de validación cruzada se elige (F1 macro por defecto); la semilla está en `src/config/ajustes.py`; cada benchmarking entrena copias nuevas. SHAP recibe los datos escalados. Entrenar usa solo las predictoras elegidas, y Explicar dejó de avisar que la configuración «difiere» sin haber cambiado.
- Por qué: había fuga de datos en la validación cruzada y las explicaciones se calculaban sobre datos que el modelo no veía (H10, H11). La página de entrenamiento ignoraba la selección y usaba todas las columnas.
- Resultado medible: literales `random_state=42` 20 → 0; tests 143 → 158. En un dataset sintético de 200 filas con 15% de una clase: regresión, mismas métricas de test y validación cruzada con diferencias de hasta 0,003; clasificación, accuracy de test de la regresión logística 0,90 → 0,95 (cambia la partición) y puntaje de validación cruzada 0,93 (accuracy) → 0,80 (F1 macro).
- Riesgo y verificación: tests del escalado por pliegue, la estratificación, las copias, la métrica, SHAP y las páginas 05 y 09.
- Rompe: los benchmarkings anteriores no son comparables y para explicarlos hay que volver a entrenar; `preparar_datos` ya no escala y devuelve además los avisos; se elimina `obtener_configuracion_modelo`.

### 2026-12-14 · #8 · Configuración central y negocio sin Streamlit
- Qué cambió: `src/config/ajustes.py` entrega el backend y las credenciales; solo `secretos.py` lee `st.secrets`; `cargar_datos_entrada` recibe el DataFrame y `persistir_dataframe` el estado donde guardarlo.
- Por qué: la base de datos y el dominio no se podían usar ni probar sin Streamlit (H6).
- Resultado medible: módulos fuera de la interfaz que importan Streamlit 4 → 0; lectores de `st.secrets` 3 → 1; tests 138 → 143.
- Riesgo y verificación: un test importa y ejecuta el negocio con Streamlit bloqueado; la explicación de un modelo sintético y el arranque de la app, sin errores.
- Rompe: cambian las firmas de `cargar_datos_entrada` y `persistir_dataframe`; fuera de `app.py`, la configuración sale solo de variables de entorno.

### 2026-12-14 · #3 · Errores explícitos
- Qué cambió: datasets, serialización, análisis de calidad, evaluación y carga de modelos lanzan `ErrorDeOperacion` y la pantalla muestra el motivo; el reporte avisa si falta un gráfico; los `except` que quedan usan tipos específicos o dejan rastro. La lista de benchmarkings anteriores de Evaluar ahora consulta la base de la aplicación con las columnas correctas.
- Por qué: las fallas se perdían y las pantallas seguían como si nada (H17). Esa lista nunca había funcionado: el error estaba silenciado.
- Resultado medible: hallazgos `S110`/`S112` exceptuados 8 archivos → 0; funciones que devolvían `None` ante un fallo 4 → 0; tests 112 → 138.
- Riesgo y verificación: un test del camino de error por función modificada y dos de páginas; carga de un benchmarking real sobre datos sintéticos.
- Rompe: `guardar_dataset`, `cargar_dataset_fisico`, `serializar_modelo`, `deserializar_modelo` y las funciones del analizador y evaluador lanzan en lugar de devolver `None` o vacío. En Supabase, si no se puede borrar el archivo, el dataset no se elimina.

### 2026-12-14 · #2 · Auditoría confiable
- Qué cambió: un fallo de auditoría deja el evento en stderr; la fecha va en UTC con el mismo formato en ambos backends; queda un solo camino de escritura; la tabla solo admite altas.
- Por qué: los eventos se perdían en silencio, cada backend guardaba una hora distinta y los registros se podían alterar (H2, H17).
- Resultado medible: `except` que tragaban la auditoría 3 → 0; caminos de escritura 2 → 1; tests 108 → 112.
- Riesgo y verificación: tests del fallo, del formato de fecha y de los triggers; en una copia de la base local no cambió ninguna fila; en Supabase se aplicaron los triggers y un `UPDATE` falla.
- Rompe: `fecha` en SQLite pasa de hora local a UTC en otro formato; `UPDATE` y `DELETE` sobre `auditoria` fallan; desaparecen `setup_logger` y `SQLiteHandler`.

### 2026-12-14 · #6 · Código muerto y funciones paralelas
- Qué cambió: se borraron las funciones que nada llamaba, incluidas las dos `convertir_unidades` y las dos `estandarizar_fechas`, y el paquete `src/seguridad/`, que quedó vacío. `footer` y `emit` se conservan: los llaman fpdf y logging.
- Por qué: había que leer y mantener código que no se ejecutaba; en #16 se corrigió una función sin uso.
- Resultado medible: funciones sin referencias 40 → 0 (salvo las 2 excepciones); líneas de `app.py`, `src/` y `pages/` 13.986 → 11.938; módulos de más de 600 líneas 6 → 4; tests 127 → 108, porque se fueron los de funciones borradas.
- Riesgo y verificación: un test falla si vuelve a haber una función sin llamar y otro si se importa algo que no existe; `vulture` al 60% solo marca `footer`; todas las pantallas cargan.
- Rompe: ya no hay funciones para crear usuarios ni para consultar un reporte o una sesión por su identificador. El administrador inicial lo sigue creando `init_db`.

### 2026-12-14 · #5 · Dependencias y datos fuera del repo
- Qué cambió: `requirements.txt` declara solo lo que el código usa; el dataset versionado sale del repositorio y `data/` queda ignorado; los CSV en Latin-1 se cargan.
- Por qué: instalar traía paquetes sin uso y había datos en el repositorio (H16, H18). Sin `chardet`, un CSV de Excel con tildes fallaba.
- Resultado medible: paquetes declarados 155 → 15; un entorno nuevo instala 95, contando los de desarrollo; tests 123 → 127.
- Riesgo y verificación: instalación desde cero en un entorno nuevo con tests y arranque de la app; CI en 3.11 y 3.13. Un test exige declarar todo paquete importado.
- Rompe: al actualizar una copia del repositorio, Git borra el Parquet que estaba versionado.

### 2026-12-14 · #7 · Secretos y sesión
- Qué cambió: el `cookie_key` y la contraseña del administrador inicial salen de secrets o de variables de entorno; sin ellos la app avisa qué configurar y se detiene. `secrets.toml.example` pasa a estar versionado.
- Por qué: los dos estaban publicados y la clave permitía entrar sin contraseña (H8).
- Resultado medible: credenciales literales en el código 2 → 0; tests 115 → 123.
- Riesgo y verificación: tests de la lectura, del alta del administrador y del login con cookie válida y falsificada. Las contraseñas ya guardadas se cambian aparte.
- Rompe: sin `AUTH_COOKIE_KEY` no se puede iniciar sesión; una base sin usuarios exige `AUTH_ADMIN_PASSWORD`; `init_db` recibe una función que entrega la contraseña.

### 2026-12-14 · #17 · Reporte PDF: interpretabilidad y datos faltantes
- Qué cambió: las importancias SHAP se guardan como `{variable: valor}`; el reporte toma el nombre del archivo cargado y el criterio con que se recomendó el modelo. El gráfico de comparación muestra los R2 negativos y el de SHAP ya no amplía el ruido de redondeo.
- Por qué: cada página escribía un dato con un formato o nombre que el generador no leía.
- Resultado medible: datos vacíos en el PDF 3 → 0; tests 110 → 115.
- Riesgo y verificación: un test recorre SHAP sobre un modelo sintético hasta el texto del PDF y otro ejecuta la página de reporte. Los valores SHAP siguen calculándose sobre datos sin escalar (ver hallazgos).
- Rompe: la tabla `reportes` y la auditoría guardan ahora el nombre del archivo donde antes decía `dataset`.

### 2026-12-14 · #16 · Correcciones de la página Validar Datos
- Qué cambió: las opciones de corrección se traducen a tipos; "categórica" convierte a `category` y "fecha" devuelve fechas reales, leídas con un único formato (ISO, luego día/mes/año). La extracción respeta las variables elegidas y los duplicados auditan la sesión correcta. Los mensajes de corrección, duplicados y extracción sobreviven al redibujado e indican cuántas filas se borraron o qué columnas se crearon. Los agrupamientos usan `observed=True`.
- Por qué: todas las opciones daban error, la selección de variables entraba como `id_sesion` y los mensajes se borraban antes de verse.
- Resultado medible: opciones con error: todas → ninguna; tests 86 → 110.
- Riesgo y verificación: tests de la página con `AppTest` y del transformador; los de agrupamiento fallan sin `observed=True`.
- Rompe: `corregir_tipo_datos` a `datetime` devolvía texto y ahora devuelve fechas; una columna numérica convertida a categórica entra al modelo como one-hot.

### 2026-12-14 · #15 · Variables categóricas llegan al modelo
- Qué cambió: las columnas one-hot y las booleanas pasan al modelo como números.
- Por qué: se descartaban antes de entrenar, sin aviso en pantalla.
- Resultado medible: en el CSV de verificación entran las 5 predictoras (8 columnas codificadas); tests 82 → 86.
- Riesgo y verificación: tests y verificación manual completa. La sección SHAP del PDF sale vacía por una causa anterior (ver hallazgos).
- Rompe: los benchmarkings anteriores con variables categóricas o booleanas no son comparables con los nuevos; para incluirlas hay que reentrenar.

### 2026-12-14 · #1 · Orden de argumentos de `log_audit`
- Qué cambió: la firma es solo por nombre y las 78 llamadas posicionales pasaron a ser por nombre.
- Por qué: 42 llamadas guardaban los campos de auditoría en columnas equivocadas (H1).
- Resultado medible: llamadas cruzadas 42 → 0; posicionales 78 → 0; tests 79 → 82.
- Riesgo y verificación: un test serializa un modelo y comprueba cada columna; otro revisa todas las llamadas sin ejecutarlas. CI en verde en la rama. La app no se probó a mano.
- Rompe: las filas nuevas y las anteriores tienen distinta disposición; ver `ARQUITECTURA.md`.

### 2026-12-14 · #4 · pytest, ruff y CI
- Qué cambió: `pyproject.toml`, `tests/`, `requirements-dev.txt` y CI en Python 3.11 y 3.13. `.gitignore` ya no oculta `.github/workflows/`.
- Por qué: no había tests ni CI (H3); los refactores siguientes necesitan una red.
- Resultado medible: tests 0 → 79; CI ninguna → ruff y pytest en cada push. Quedan 33 hallazgos de ruff exceptuados.
- Riesgo y verificación: sin cambios en `src/` ni `pages/`. CI en verde en la rama; los tests no escriben en ninguna base.

## Hallazgos fuera de alcance

- Pylance marca errores de tipos en las páginas (24 en `10_Reporte`): `_Clave.__get__` de `src/state/estado.py` no declara qué devuelve. No se encontró un fallo al ejecutar. Probable arreglo, sin probar: declarar `Any`. Además, las funciones piden `usuario: str` y `estado.usuario` devuelve el id o «sistema» (visto en PEN-25).

## Verificación manual después de cada refactor

Con un CSV sintético, nunca con datos reales. Obligatoria tras #8, #9, #10, #11, #12, #13, #14 y ST-6.

1. Iniciar sesión: aparece la Bienvenida y el menú tiene todos los pasos posteriores a «Cargar datos» bloqueados (con candado). Abrir una dirección interna (por ejemplo `/entrenar`) sin sesión lleva al login.
2. Cargar el CSV: el botón «Continuar» del menú y el pie de la página proponen «Validar datos». «Configurar datos» sigue bloqueado hasta pasar por Validar.
3. Validar, analizar la calidad (opcional) y configurar objetivo y predictoras.
4. Entrenar: ya muestra el objetivo y el tipo confirmados, y la barra avanza («Entrenando n de 8: modelo»). Al terminar, volver a la página no reentrena.
5. Evaluar un modelo: la matriz de confusión usa los nombres de las clases y, con «Normalizar», el texto sigue en cantidades enteras.
6. Validación cruzada (barra por fases), recomendación y explicar el modelo (barra con las filas de SHAP). Salir de cada página y volver: el resultado sigue ahí, sin recalcular y sin filas nuevas en `auditoria`.
7. Generar el reporte PDF. Predecir con datos nuevos: con el mismo CSV del entrenamiento ninguna fila queda sin predicción; sin una de las columnas, se rechaza y dice cuál falta. Volver a la página no repite la auditoría.
8. Volver a Entrenar: se ven los resultados y no se entrena de nuevo.
9. En Configurar, cambiar una predictora y confirmar: el diálogo lista lo que se descarta; «Cancelar» no cambia nada. En Cargar, «Cargar un dataset diferente» pregunta antes de reemplazar. Sin trabajo hecho, ninguno de los dos pregunta. En Configurar, «Modificar configuración», cambiar algo y salir sin confirmar: Entrenar sigue con lo confirmado; al volver, la edición sigue ahí con un aviso y «Descartar cambios» vuelve al resumen. En Validar, con algo ya configurado, aplicar correcciones, extraer variables y eliminar duplicados dicen qué se descarta.
10. Consultar la tabla `auditoria`: hay filas de cada paso con `usuario`, `accion`, `entidad` e `id_entidad` en su columna, y ninguna repetida por haber navegado o redibujado.
