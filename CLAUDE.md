# CLAUDE.md

Responder en español, de forma breve y práctica.

## Proyecto

analitica-farma: aplicación Streamlit de analítica para datos de procesos farmacéuticos (carga y validación de datos, modelos de ML, reportes, auditoría). Fue el proyecto final de Licenciatura del desarrollador, ya aprobado. Un único desarrollador, sin equipo ni QA. El objetivo actual es mejorar calidad, mantenibilidad y capacidad de explicación mediante refactor incremental.

## Fuente de verdad

- El backlog está en `BACKLOG.md` y en los 18 issues de GitHub (5 milestones). Los criterios de aceptación están en ambos. El número del backlog no es el de GitHub: la equivalencia está en `docs/REFACTOR.md`.
- Antes de tocar código leer `docs/ARQUITECTURA.md` y `docs/DECISIONES.md`.
- Los refactores y su estado están en `docs/REFACTOR.md`.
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

- No volver a auditar. No proponer reescribir el proyecto ni cambiar de tecnología: la capa de datos sigue con `sqlite3` y el cliente de Supabase, sin ORM ni herramientas de migración. No agregar funcionalidades nuevas.
- Sin Scrum, ceremonias ni documentación corporativa. Mantener los documentos breves.
- Un issue a la vez, en este orden: #4 → #1 → #15 → #16 → #17 → #7 → #5 → #6 → #2 → #3 → #8 → #14 → #18 → #9 → #12 → #13 → #11 → #10. No empezar un issue sin sus dependencias cerradas (columna "Depende de" de `docs/REFACTOR.md`).
- Los issues con etiqueta `decisión` obligan a elegir. No decidir por cuenta propia: presentar las opciones y registrar la elegida en `docs/DECISIONES.md`.
- Al cerrar un issue: agregar la entrada en `docs/REFACTOR.md` y marcarlo como terminado; si hubo elección, anotarla en `docs/DECISIONES.md`; borrar de `docs/ARQUITECTURA.md` la brecha que resuelve. Donde un issue dice "CHANGELOG", se entiende `docs/REFACTOR.md`.
- Tras #8, #9, #10, #11, #12, #13 y #14, correr la verificación manual de `docs/REFACTOR.md`.
- Preferir código simple, con nombres claros. Comentar el porqué, no el qué: el proyecto debe poder explicarse.

## Reglas para código nuevo

- `log_audit` siempre con argumentos por nombre. Orden de la firma: `usuario`, `accion`, `entidad`, `id_entidad`, `detalles`, `id_sesion`.
- Sin `except` que trague la excepción; si es deliberado, un comentario lo justifica. No devolver `None` para indicar un error.
- Sin `import streamlit` fuera de `app.py`, `pages/`, `src/ui/` y `src/state/`. `st.secrets` solo en un adaptador.
- Sin `get_backend()` ni `sqlite3.connect` fuera de `src/database/`.
- Sin `st.cache_data` en funciones que auditan o leen la sesión.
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