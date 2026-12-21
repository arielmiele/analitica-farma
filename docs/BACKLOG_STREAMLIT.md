# Backlog 2: Streamlit al día y app más fácil de usar

Abierto el 19/12/2026, después de cerrar el refactor de [BACKLOG.md](BACKLOG.md).

**Objetivo:** actualizar Streamlit, trabajar con sus skills oficiales y hacer el flujo de uso más amigable.

**Punto de partida:** Streamlit 1.46.0, Python 3.11 y 3.13 en CI (3.11 en el devcontainer), 248 tests en verde. Última versión consultada: 1.68.0 (1/12/2026).

## Orden y estado

| # | Issue | Tarea | Depende de | Decisión | Estado |
|---|---|---|---|---|---|
| ST-1 | #43 | Actualizar Streamlit | — | sí | Terminado |
| ST-2 | #44 | Instalar las skills de Streamlit | ST-1 | sí | Terminado |
| ST-3 | #45 | Revisión técnica de la app | ST-2 | — | Terminado |
| ST-4 | #46 | Revisión del flujo de usuario | ST-2 | sí | Terminado |
| ST-5 | #47 | Aplicar las mejoras técnicas | ST-3 | — | Terminado |
| ST-6 | #48 | Aplicar el nuevo flujo | ST-4, ST-5 | — | En curso (A a D y P hechas, E en revisión) |

## ST-1 · Actualizar Streamlit

**Decisión:** salto directo a la última versión (recomendado: hay tests y checklist), en dos pasos (1.57 y después la última) o quedarse.

**Alcance:**
- Confirmar la última versión y leer las [notas](https://docs.streamlit.io/develop/quick-reference/release-notes) desde la 1.46. Lo de 1.60 a 1.65 se consultó solo resumido.
- Comprobar **primero** que `streamlit-authenticator==0.3.3` funcione; es el principal riesgo. Si hay que cambiarlo de versión, presentar opciones.
- Reemplazar `use_container_width` (56 usos en `app.py`, `pages/` y `src/ui/`) y lo demás que quede obsoleto.
- Revisar lo que afecta a los tests (`AppTest`) y al devcontainer (el servidor web cambió en la 1.57).

**Criterios de aceptación:**
- [ ] `pytest` y `ruff` en verde en las dos versiones de Python de la CI.
- [ ] La app arranca sin avisos de funciones obsoletas en la consola.
- [ ] Checklist manual de [REFACTOR.md](REFACTOR.md) completa, incluidos login y logout.
- [ ] Entrada en `DECISIONES.md` por el cambio de dependencias.

## ST-2 · Instalar las skills de Streamlit

Desde la 1.57 vienen dentro del paquete y se enlazan con `streamlit skills` ([guía](https://docs.streamlit.io/develop/concepts/ai-agents/coding-agents)).

**Decisión:** solo para este proyecto (en Windows requiere el Modo de desarrollador) o para todos los proyectos (`--global`).

**Criterios de aceptación:**
- [ ] La skill aparece en una sesión nueva de Claude Code.
- [ ] Los enlaces no quedan versionados (`.gitignore`).
- [ ] Cómo instalarlas queda anotado en el README.

## ST-3 · Revisión técnica de la app

Revisar contra las skills y las [buenas prácticas](https://docs.streamlit.io/develop/concepts/design/best-practices). **No cambia código.** No es una auditoría nueva del proyecto: solo el uso de Streamlit.

**Criterios de aceptación:**
- [ ] Lista priorizada en este documento: hallazgo, dónde, beneficio, esfuerzo y riesgo.
- [ ] El desarrollador elige cuáles entran en ST-5.

### Resultado (19/12/2026)

Contra las skills de Streamlit 1.68, **por lectura del código**: la app no se levantó. Ordenada por beneficio frente a esfuerzo y riesgo. A = alto, M = medio, B = bajo.

| # | Hallazgo y propuesta | Dónde | Beneficio | Esfuerzo | Riesgo |
|---|---|---|---|---|---|
| 1 | Entrenar ignora el tipo de problema elegido en Configurar: preselecciona el detectado y lo pisa. Sin objetivo, además guarda la primera columna. Respetar lo configurado. | `ui/entrenamiento._elegir_objetivo` | A: hoy se puede entrenar otro problema sin notarlo | B | B |
| 2 | Cada redibujo vuelve a auditar (cualquier clic en la página suma filas). Auditar una vez por acción. | `00_Logueo`, `02`, `03`, `07`, `09` | A: auditoría legible y regla del proyecto cumplida | M | B |
| 3 | Elegir un modelo alternativo (o el del benchmarking) solo lo audita: Explicar y Reporte siguen con el recomendado o sin ninguno. Guardar la elección en el estado. | `ui/recomendacion._seleccionar` | A | B | M: cambia qué sale en el reporte |
| 4 | El reporte ya generado sigue ofreciéndose después de una nueva recomendación o explicación. Invalidarlo. | `estado`, `ui/recomendacion`, `09` | A: evita descargar un PDF viejo | B | B |
| 5 | `st.rerun()` borra los avisos apenas se dibujan: advertencias y éxito al cargar, y el resumen de problemas al entrar a Analizar Calidad. Usar `guardar_aviso`. | `01`, `03` | M: hoy no se ven | B | B |
| 6 | Borrar un dataset guardado y «Gestionar duplicados» actúan con un clic. Confirmar con `st.dialog` y decir qué se borra. | `01`, `02` | A: el borrado de un dataset no se deshace | B | B |
| 7 | La carga anuncia 500 MB, pero Streamlit corta en 200 MB (no hay `config.toml`). Además `.gitignore` excluye `.streamlit/config.toml`. Decidir el límite y versionar la configuración. | `01`, `.gitignore` | M | B | B |
| 8 | `st.cache_data` en la función que carga el CSV y audita: al repetir un archivo no quedan sus registros, y la caché es común a todas las sesiones. Quitarla. | `01.procesar_archivo_csv` | M: regla del proyecto | B | B |
| 9 | Al tocar «Modificar configuración» se pierde la objetivo, y al reelegirla vuelven todas las predictoras. Iniciar los widgets con lo guardado. | `04` | M | B | B |
| 10 | Los valores de los widgets se pierden al cambiar de página (% de test, métrica, criterio, opciones de gráficos). Usar `persist_state="session"`. | `ui/entrenamiento`, `ui/recomendacion`, `ui/validacion_cruzada`, `ui/evaluacion` | M | B | B |
| 11 | Los resultados de Explicar y Validación Cruzada solo existen en el clic: al volver o mover un control, desaparecen. Guardarlos en el estado y mostrarlos desde ahí. | `09`, `ui/validacion_cruzada/analisis` | M: no hay que recalcular | M | M: hay que invalidarlos bien |
| 12 | Las figuras de matplotlib no se cierran: la memoria crece con cada redibujo. Cerrarlas después de usarlas. | `ui/graficos`, `ui/evaluacion` | M | B | B |
| 13 | `init_db` corre en cada interacción (con Supabase, una consulta cada vez). `st.cache_resource`. | `app.py` | M con Supabase, B con SQLite | B | B |
| 14 | Las pestañas ejecutan todo su contenido aunque no se vean, y Analizar Calidad recalcula las métricas en cada clic. Pestañas con `on_change="rerun"` y cálculo una vez por dataset. | `ui/evaluacion`, `03` | M, A con datos grandes | M | M: hay variables que una pestaña define para otra |
| 15 | Ninguna tabla, gráfico ni imagen tiene `alt=`, y el `page_title` global tapa el título de cada página. | `pages/`, `src/ui/`, `app.py` | B a M: accesibilidad | M | B |
| 16 | Detalles de componentes: `st.segmented_control` en selectores cortos, `hide_index` en tablas, iconos Material en lugar de emojis, colores fijos en el gráfico de curvas. | `pages/`, `src/ui/` | B | M | M: hay tests que buscan widgets por tipo y texto |

**Revisado y sin propuesta:** migrar los gráficos a `st.echarts_chart` (mucho cambio y el reporte usa matplotlib), pasar el login a `st.login` (exige un proveedor OIDC: cambia de tecnología) y renombrar `pages/` a `app_pages/` (sin beneficio con `st.navigation`). No hay `use_container_width`, `unsafe_allow_html` ni avisos de obsolescencia de Streamlit en los tests.

**Elegidos para ST-5 (19/12/2026):** 1 a 9 y 12; en el 7, límite de 200 MB. Los hallazgos 11 y 14 se revisan después de ST-4. El resto queda sin fecha.

**Para ST-4:** «Explicar Modelo» sin recomendación corta la página sin botones para volver; la barra lateral podría navegar con `st.page_link`.

## ST-4 · Revisión del flujo de usuario

Recorrer la app funcionando, con datos sintéticos, de punta a punta. **No cambia código.**

**Decisión:** nivel de cambio.
1. Retoques: títulos, textos, orden y nombres coherentes.
2. Flujo guiado (recomendado): lo anterior, más progreso navegable, botón de «siguiente paso» y pasos habilitados según lo completado.
3. Rediseño: fusionar páginas.

**Criterios de aceptación:**
- [x] Mapa del flujo actual y problemas, por prioridad.
- [x] Maquetas simples del flujo propuesto, aprobadas antes de implementar.

**Elegido (20/12/2026):** nivel 2, flujo guiado, con las maquetas de abajo. Ver [DECISIONES.md](DECISIONES.md).

### Recorrido (20/12/2026)

Con la app funcionando, en una copia aislada con SQLite y dos CSV sintéticos (clasificación y regresión), en Edge a 1366×850. «V» = visto; «L» = por lectura.

#### Flujo actual

| Pantalla (menú) | Necesita | Cómo se sigue | Sin lo previo |
|---|---|---|---|
| Bienvenida | sesión | botón «Cargar datos» | — |
| Cargar Datos | — | «Validar Datos», al final | — |
| Validar Datos | datos | «Continuar con el análisis», **solo si no hay duplicados** | botón a Cargar |
| Analizar Calidad | datos | «Configurar Datos», al final | botón a Cargar |
| Configurar Datos | datos | tipo → variables → resumen → «Entrenar Modelos» | botón a Cargar |
| Entrenar Modelos | datos | objetivo y tipo otra vez → iniciar → fechas → confirmar; botones a Evaluar o Recomendar | texto «vaya al menú» |
| Evaluar Modelos | entrenamiento | tres botones | texto y benchmarkings anteriores |
| Validación Cruzada (opcional) | entrenamiento | dos botones | toda la teoría y después el aviso |
| Recomendar Modelo | entrenamiento | «Explicar Modelo», solo tras pedir la recomendación | texto |
| Explicar Modelo | recomendación | «Ir a la Generación de Reporte» | **sin botones para salir** |
| Generar Reporte | nada | cerrar sesión | genera un PDF casi vacío |

#### Problemas, por prioridad

«Nivel» es el menor nivel de cambio que lo resuelve: 1 retoques, 2 flujo guiado, 3 rediseño.

| # | P | Problema | Visto | Nivel |
|---|---|---|---|---|
| F1 | Alta | El paso siguiente no se ve: el progreso queda plegado y debajo de las 11 entradas del menú (fuera de la pantalla), y los botones de avance están al final de páginas de 2.000 a 6.000 px. | V | 2 |
| F2 | Alta | El progreso no es fiable: se dibuja antes que la página y va una acción atrasado; marca «Validación cruzada» sin haberla hecho y «Evaluar» sin evaluar; «Validar y analizar» queda pendiente aunque se haya configurado; no incluye el Reporte (dice 8/8 sin PDF). El panel del modelo aparece recién en la acción siguiente. | V | 2 |
| F3 | Alta | Con duplicados, Validar no ofrece continuar: solo «Eliminar duplicados». | V | 1 |
| F4 | Alta | La corrección de tipos viene marcada pero con la opción «Mantener»: «Aplicar» responde que no se seleccionó nada y el cartel rojo queda. | V | 1 |
| F5 | Alta | Las 11 páginas se ven siempre y cada una reacciona distinto si falta algo (ver tabla). | V | 2 |
| F6 | Alta | Entrenar vuelve a pedir objetivo y tipo, ya confirmados en Configurar, y permite cambiarlos; las fechas piden otro clic. | V | 2 |
| F7 | Media | Cargar otro dataset o cambiar la configuración descarta todo lo posterior sin avisar. | V | 2 |
| F8 | Media | La explicación y la validación cruzada desaparecen al volver a la página (hallazgo 11). | V / L | 2 |
| F9 | Media | Recomendar tiene tres botones para elegir modelo y no dice que, sin elegir, se usa el recomendado. | V | 1 |
| F10 | Media | Recargar en una pantalla interna muestra «Page not found», en inglés, y vuelve al login; el trabajo se pierde. | V | 2 |
| F11 | Media | El login está en inglés («Username», que en realidad es el email) y el error se borra en el siguiente redibujo. | V / L | 1 |
| F12 | Media | Nombres que no coinciden: Entrenar se titula «Evaluación de Modelos» y su botón es «Iniciar evaluación»; solo tres títulos van numerados; «Deslogueo» y «Cerrar Sesión»; se mezclan voseo, tuteo y usted. | V | 1 |
| F13 | Media | Textos técnicos: «Modelos deserializados», «SQLite/Supabase», `Cv_Score_Media`, `object`/`float64`, «clasificacion» sin tilde, rutas de archivo en la ayuda del progreso. | V | 1 |
| F14 | Baja | Mucho texto fijo antes de la acción (teoría de Validación Cruzada, vista del dataset repetida en Explicar, Bienvenida que repite el menú). | V | 1 |
| F15 | Baja | Validar avisa que una fecha de valores únicos no conviene como predictora y Configurar la preselecciona. | V | 1 |

**Defectos que no son de flujo** (no se corrigen en ST-4):
- La interpretación de la matriz de confusión llama «0» y «1» a las clases, no «aprobado» y «rechazado» (V).
- La validación cruzada recomienda a la vez reducir y aumentar la complejidad del modelo (V).

#### Opciones de nivel de cambio

| Nivel | Incluye | Resuelve | Esfuerzo | Riesgo |
|---|---|---|---|---|
| 1. Retoques | Títulos, textos, orden, idioma y los botones de F3, F4 y F9 | F3, F4, F9, F11 a F15 | Bajo | Bajo |
| 2. Flujo guiado (recomendado) | Lo anterior y un menú propio que es el progreso, pasos bloqueados hasta tener lo previo y el paso siguiente a la vista | Todos; F6 en parte | Medio | Medio: cambia la navegación y sus tests |
| 3. Rediseño | Fusionar páginas: Datos (cargar, validar, analizar), Modelo (configurar, entrenar), Resultados, Reporte | Todos | Alto | Alto: rehace páginas, tests y checklist |

#### Maquetas del flujo guiado (nivel 2)

Barra lateral: reemplaza al menú actual y al panel «Progreso» (`st.navigation(position="hidden")` y `st.page_link`, con `disabled` para lo bloqueado).

```
 Analítica Farma
 lotes.csv · 300 × 6
 ─────────────────────────
 DATOS
   ✅ 1 Cargar
   ✅ 2 Validar
   ✅ 3 Analizar calidad      (opcional)
   ✅ 4 Configurar
 MODELOS
 ▶ ⏳ 5 Entrenar
   🔒 6 Evaluar              (opcional)
   🔒 7 Validación cruzada   (opcional)
   🔒 8 Recomendar
   🔒 9 Explicar             (opcional)
 REPORTE
   🔒 10 Generar reporte
 ─────────────────────────
 Administrador · Cerrar sesión
```

Los pasos opcionales no frenan el avance. Sin pasar por Analizar calidad, el reporte sale sin esa sección (como hoy).

Encabezado y cierre de cada paso (el botón de avance se repite arriba):

```
 Paso 5 de 10 · Entrenar modelos          [ Siguiente: Recomendar → ]
 Objetivo: resultado (clasificación) · 5 predictoras     Cambiar
 ──────────────────────────────────────────────────────────────────
 … contenido del paso …
 ──────────────────────────────────────────────────────────────────
 [ ← Configurar ]                         [ Siguiente: Recomendar → ]
```

Antes de completar el paso, «Siguiente» está deshabilitado y dice qué falta.

Paso sin lo previo (igual en todas las páginas):

```
 Paso 8 de 10 · Recomendar modelo
 🔒 Primero hay que entrenar los modelos.
 [ Ir a Entrenar → ]
```

Aviso antes de perder trabajo (cargar otro dataset o cambiar la configuración):

```
 ┌ Cambiar la configuración ──────────────────┐
 │ Se descartan los modelos entrenados,       │
 │ la recomendación, la explicación y         │
 │ el reporte.                                │
 │              [ Cancelar ]  [ Cambiar ]     │
 └────────────────────────────────────────────┘
```

## ST-5 · Aplicar las mejoras técnicas

Las elegidas en ST-3, en cambios chicos.

**Criterios de aceptación:**
- [ ] Mismo comportamiento visible, salvo lo aprobado.
- [ ] Tests en verde y checklist manual.

## ST-6 · Aplicar el nuevo flujo

El nivel elegido en ST-4 (2, flujo guiado), por etapas con prueba manual en cada una.

**Incluye además:**
- Hallazgo 11 de ST-3: guardar la explicación y la validación cruzada y mostrarlas al volver.
- Como cambio aparte, la interpretación de la matriz de confusión: con la matriz normalizada redondea a 0 o 1, y nombra las clases «0» y «1».

**Queda sin fecha:** el hallazgo 14 de ST-3 y las fechas día/mes leídas como mes/día.

**Estado por etapas** (una rama y un PR cada una; todos con `Refs #48`, el issue se cierra al terminar la última):

| Etapa | Qué | PR | Estado |
|---|---|---|---|
| A | Textos, nombres y botones coherentes (F3, F4, F9, F11 a F15) | #56 | Mergeada |
| B | No perder resultados al navegar: Explicar y Validación cruzada guardan su resultado; auditoría en el cálculo (F8, hallazgo 11) | #57 | Mergeada |
| C | Menú propio (`src/state/flujo.py`, `src/ui/menu.py`), progreso fiable, bienvenida, dirección interna sin sesión lleva al login (F1, F2, F10) | #58 | Mergeada |
| D | Encabezado y pie de cada paso (`src/ui/flujo.py`), pasos bloqueados, «Continuar» en el menú, Entrenar muestra la configuración confirmada (F5, F6), Validación cruzada sin pasar por Evaluar, entrenamiento anterior solo si coincide | #59 | Mergeada |
| P | Progreso visible en los cálculos largos (ver abajo): barra en Entrenar, Validación cruzada y SHAP (`src/ui/progreso.py`, `al_avanzar` en el dominio) | #60 | Mergeada |
| E | Avisar antes de perder trabajo (F7): diálogo solo si hay algo que descartar, al cargar otro dataset y al confirmar una configuración distinta (`flujo.trabajo_hecho_desde`, `estado.cambia_la_configuracion`, `boton_con_confirmacion(pedir=…)`). Sin aviso, por ahora: correcciones de Validar y «Cambiar tipo de problema» | #61 | En revisión |
| F | Matriz de confusión: con la matriz normalizada se redondea a 0 o 1 y las clases salen «0» y «1» (`src/modelos/interpretaciones.py`, pasar los nombres desde `src/ui/evaluacion/clasificacion.py`) | — | Pendiente, cambio aparte |
| Cierre | Actualizar la verificación manual de `REFACTOR.md` (menú, bloqueos, pie, volver a páginas), `ARQUITECTURA.md` (`flujo.py`, `menu.py`, estado nuevo: `explicacion_vista`, `validacion_cruzada`, `pasos_vistos`), README si menciona el menú; entrada de ST-6 en `REFACTOR.md`; retirar los hallazgos resueltos; marcar ST-6 como terminado | — | Pendiente |

**Etapa P · progreso en los cálculos largos** (analizada, sin implementar). Los tres sitios donde el usuario espera sin ver nada:
- SHAP (`src/modelos/explicador.py`, una sola llamada `explainer(datos_shap)`): medido con un RandomForest de 100 árboles, 500 filas y 12 variables, tarda unos 67 s. Calcular en lotes de filas da exactamente los mismos valores (diferencia 0.0) y no suma tiempo, así que se puede mostrar «240 de 500 filas» con tiempo restante estimado.
- Entrenar (`entrenador.ejecutar_benchmarking`): bucle de 8 modelos, progreso por modelo («Entrenando 3 de 8: SVC»).
- Validación cruzada (`generar_analisis_completo_validacion_cruzada`): dos llamadas largas de scikit-learn; progreso por fases, no dentro de las curvas de aprendizaje.
- Diseño: cada cálculo recibe un parámetro opcional `al_avanzar(hecho, total, texto)` (el dominio no importa Streamlit) y la página lo conecta a `st.progress` o `st.status`. La auditoría no cambia. Límite: tocar otro control mientras corre corta el cálculo (pasa igual con el spinner); no hay «Cancelar». Reporte (PDF) y Evaluar: sin medir, solo se incluyen si se cronometran lentos.

**Criterios de aceptación:**
- [ ] Se puede ir de cargar datos al reporte sin buscar cuál es el paso siguiente.
- [ ] No se pierden los resultados al navegar y redibujar no reentrena ni duplica auditoría.
- [ ] Tests de navegación y checklist manual actualizada.

## Fuera de este backlog

Candidatos para después, ya anotados en «Hallazgos fuera de alcance» de [REFACTOR.md](REFACTOR.md): fechas día/mes leídas como mes/día y la interpretación de la matriz de confusión normalizada. Si ST-4 toca esas pantallas, proponer incluirlos.
