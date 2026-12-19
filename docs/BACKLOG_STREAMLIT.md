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
| ST-4 | #46 | Revisión del flujo de usuario | ST-2 | sí | Pendiente |
| ST-5 | #47 | Aplicar las mejoras técnicas | ST-3 | — | Pendiente |
| ST-6 | #48 | Aplicar el nuevo flujo | ST-4, ST-5 | — | Pendiente |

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

**Primeras observaciones (por lectura, a confirmar):**
- La página de Entrenar se titula «Evaluación de Modelos».
- El progreso de la barra lateral no permite navegar y su ayuda muestra la ruta del archivo.
- Las 11 páginas se ven aunque falten datos.
- Hay textos técnicos a la vista («Modelos deserializados», «SQLite/Supabase»).

**Criterios de aceptación:**
- [ ] Mapa del flujo actual y problemas, por prioridad.
- [ ] Maquetas simples del flujo propuesto, aprobadas antes de implementar.

## ST-5 · Aplicar las mejoras técnicas

Las elegidas en ST-3, en cambios chicos.

**Criterios de aceptación:**
- [ ] Mismo comportamiento visible, salvo lo aprobado.
- [ ] Tests en verde y checklist manual.

## ST-6 · Aplicar el nuevo flujo

El nivel elegido en ST-4, por etapas con prueba manual en cada una.

**Criterios de aceptación:**
- [ ] Se puede ir de cargar datos al reporte sin buscar cuál es el paso siguiente.
- [ ] No se pierden los resultados al navegar y redibujar no reentrena ni duplica auditoría.
- [ ] Tests de navegación y checklist manual actualizada.

## Fuera de este backlog

Candidatos para después, ya anotados en «Hallazgos fuera de alcance» de [REFACTOR.md](REFACTOR.md): fechas día/mes leídas como mes/día, «Gestionar duplicados» borra sin confirmar y la interpretación de la matriz de confusión normalizada. Si ST-4 toca esas pantallas, proponer incluirlos.
