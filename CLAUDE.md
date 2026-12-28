# CLAUDE.md

Responder en español, de forma breve y práctica.

## Proyecto

analitica-farma: aplicación Streamlit de analítica para datos de procesos farmacéuticos (carga y validación de datos, modelos de ML, reportes, auditoría). Fue el proyecto final de Licenciatura del desarrollador, ya aprobado. Un único desarrollador, sin equipo ni QA. El refactor incremental terminó (18 issues). El objetivo actual es actualizar Streamlit y hacer la aplicación más fácil de usar, sin perder calidad ni capacidad de explicación.

## Fuente de verdad

- El backlog vigente es `docs/BACKLOG_PENDIENTES.md` (PEN-1 a PEN-11). `docs/BACKLOG_STREAMLIT.md` (ST-1 a ST-6), `docs/BACKLOG.md` y los 18 issues anteriores están cerrados.
- Antes de tocar código leer `docs/ARQUITECTURA.md` y `docs/DECISIONES.md`.
- El registro de cambios terminados y los hallazgos pendientes están en `docs/REFACTOR.md`.
- La auditoría y su validación están en `docs/historico/` y no se editan.

## Comandos

```
pip install -r requirements-dev.txt
streamlit run app.py
pytest
ruff check .
```

La configuración de `pytest` y `ruff` está en `pyproject.toml`. El despliegue usa solo `requirements.txt`.

## Reglas de trabajo

- No volver a auditar el proyecto; ST-3 y ST-4 revisan solo el uso de Streamlit y el flujo de usuario. No proponer reescribirlo ni cambiar de tecnología: la capa de datos sigue con `sqlite3` y el cliente de Supabase, sin ORM ni herramientas de migración.
- No agregar funcionalidades nuevas. Mejorar navegación, textos y presentación de lo que ya existe sí entra. Única excepción: la gestión de usuarios (PEN-19 y PEN-20).
- Sin Scrum, ceremonias ni documentación corporativa. Mantener los documentos breves.
- Una tarea a la vez, respetando la columna "Depende de" del backlog.
- Las tareas con decisión obligan a elegir. No decidir por cuenta propia: presentar las opciones y registrar la elegida en `docs/DECISIONES.md`.
- Ciclo de cada tarea: plan, aprobación, implementación sin commitear, pasos de prueba manual. Commit, push y PR solo cuando el desarrollador diga "publicá"; el merge lo hace el desarrollador. Ramas `pen-N-tema`, commits `PEN-N ...`.
- Antes de publicar, correr `ruff` y `pytest` sobre los archivos tal como están: el desarrollador puede haber ajustado valores durante la prueba manual.
- Al cerrar una tarea: agregar la entrada en `docs/REFACTOR.md` y actualizar el estado en el backlog.
- Si la tarea toca la interfaz, correr la verificación manual de `docs/REFACTOR.md`.
- Preferir código simple, con nombres claros. Comentar el porqué, no el qué: el proyecto debe poder explicarse.

## Reglas para código nuevo

- `log_audit` siempre con argumentos por nombre. Orden de la firma: `usuario`, `accion`, `entidad`, `id_entidad`, `detalles`, `id_sesion`.
- Sin `except` que trague la excepción; si es deliberado, un comentario lo justifica. No devolver `None` para indicar un error.
- Sin `import streamlit` fuera de `app.py`, `pages/`, `src/ui/` y `src/state/`. `st.secrets` solo en un adaptador.
- Sin `get_backend()` ni `sqlite3.connect` fuera de `src/database/`.
- Sin `st.cache_data` en funciones que auditan o leen la sesión.
- Las páginas orquestan: la presentación va en `src/ui/`, el cálculo en el dominio y los casos de uso con auditoría en `src/services/`.
- Redibujar una página no debe reentrenar ni duplicar auditoría.
- Estimadores de scikit-learn: copias nuevas en cada entrenamiento. Sin literales `random_state=42` nuevos; usar la semilla única cuando exista (#14).
- No llamar a `joblib.load` sobre un modelo sin verificar su hash (desde #13).
- Fechas en UTC.
- Clave de sesión canónica: `variables_predictoras`; no usar `predictores`.
- No usar ni revivir las 28 funciones sin referencias identificadas en #6; se verifican con `vulture`. `footer` de `src/reportes/generador.py` no es código muerto.
- No agregar dependencias sin una entrada en `docs/DECISIONES.md`.
- Ninguna función de `pages/` con complejidad mayor que 15; ningún módulo con más de 600 líneas.
- Tests con datos sintéticos, nunca con el parquet versionado ni con datos reales.

## Datos y secretos

- Nunca subir ni imprimir secretos, claves de Supabase, `.streamlit/secrets.toml`, datasets reales, modelos entrenados, `*.db`, logs ni exportaciones de auditoría.
- El valor anterior del `cookie_key` está en el historial de un repositorio público y se considera comprometido.
- Antes de decidir qué hacer con `data/datasets/*.parquet`, inspeccionarlo con el desarrollador (#5).