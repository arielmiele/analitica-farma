# Backlog 2: Streamlit al día y app más fácil de usar

Abierto el 19/12/2026, después de cerrar el refactor de [BACKLOG.md](BACKLOG.md).

**Objetivo:** actualizar Streamlit, trabajar con sus skills oficiales y hacer el flujo de uso más amigable.

**Punto de partida:** Streamlit 1.46.0, Python 3.11 y 3.13 en CI (3.11 en el devcontainer), 248 tests en verde. Última versión consultada: 1.68.0 (1/12/2026).

## Orden y estado

| # | Issue | Tarea | Depende de | Decisión | Estado |
|---|---|---|---|---|---|
| ST-1 | #43 | Actualizar Streamlit | — | sí | Terminado |
| ST-2 | #44 | Instalar las skills de Streamlit | ST-1 | sí | Terminado |
| ST-3 | #45 | Revisión técnica de la app | ST-2 | — | Pendiente |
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
