# analitica-farma

Aplicación para analizar datos productivos en la industria farmacéutica y recomendar modelos de machine learning. Permite cargar datos, validarlos, transformarlos, entrenar y comparar modelos, recomendar el mejor y generar reportes completos. Arquitectura modular, multipágina, con backend de datos SQLite para pruebas locales y Supabase para despliegue en Streamlit Community Cloud, y auditoría de las acciones en la tabla `auditoria`.

Más detalle: [arquitectura](docs/ARQUITECTURA.md), [decisiones](docs/DECISIONES.md), [registro de cambios](docs/REFACTOR.md) y [backlog vigente](docs/BACKLOG_PENDIENTES.md).

---

## Tabla de Historias de Usuario Implementadas y Planificadas

| HU    | Descripción breve                                                          | Criterios de aceptación principales                | Archivos/módulos clave |
|-------|---------------------------------------------------------------------------|----------------------------------------------------|----|
| HU1   | Carga de datos desde CSV y persistencia en backend activo                 | Importar, validar y almacenar datasets             | src/datos/cargador.py, pages/Datos/01_Cargar_Datos.py |
| HU2   | Configuración del problema y variables                                    | Selección de variable objetivo y predictores       | src/datos/cargador.py, pages/Datos/04_Configurar_Datos.py |
| HU3   | Validación automática de tipos, fechas y unidades                         | Detectar y sugerir correcciones                    | src/datos/validador.py, pages/Datos/02_Validar_Datos.py |
| HU4   | Transformación y limpieza de datos                                        | Aplicar transformaciones, gestionar duplicados     | src/datos/transformador.py, src/datos/limpiador.py |
| HU5   | Análisis de calidad y resumen de datos                                    | Estadísticas, visualización de calidad             | src/datos/analizador.py, pages/Datos/03_Analizar_Calidad.py |
| HU6   | Entrenamiento automático de modelos ML                                    | Benchmarking, manejo de errores, persistencia      | src/modelos/entrenador.py, pages/Machine Learning/05_Entrenar_Modelos.py |
| HU7   | Evaluación detallada de modelos                                           | Métricas, validación cruzada, comparación          | src/modelos/evaluador.py, pages/Machine Learning/06_Evaluar_Modelos.py |
| HU8   | Recomendación automática del mejor modelo                                 | Selección por criterios, justificación             | src/modelos/recomendador.py, pages/Machine Learning/08_Recomendar_Modelo.py |
| HU9   | Visualización avanzada y comparación de modelos                           | Matriz confusión, ROC, PR, residuos, exportación   | src/modelos/graficos_clasificacion.py, src/modelos/graficos_regresion.py, pages/Machine Learning/06_Evaluar_Modelos.py |
| HU10  | Validación estricta Model-View, separación lógica negocio/UI              | Lógica de negocio solo en modelos, UI solo presentación | src/modelos/evaluador.py, src/ui/, pages/ |
| HU11  | Curvas de aprendizaje y validación cruzada avanzada                       | Curvas learning, análisis de overfitting           | src/modelos/validacion_cruzada.py, src/modelos/diagnostico_modelo.py, pages/Machine Learning/07_Validacion_Cruzada.py |
| HU12  | Interpretabilidad avanzada (SHAP, importancia de variables)               | Explicaciones automáticas, visualización de importancia | src/modelos/explicador.py, pages/Machine Learning/09_Explicar_Modelo.py |
| HU13  | Generación y descarga de reportes completos (PDF)                         | Reporte PDF con resultados, gráficos y recomendaciones | src/reportes/generador.py, pages/Reportes/10_Reporte.py |
| HU14  | Optimización automática de hiperparámetros                                | Búsqueda grid/bayesiana, comparación de resultados | src/modelos/entrenador.py, src/modelos/configurador.py (no implementada) |
| HU15  | Integración MLOps y versionado de modelos                                 | Seguimiento de experimentos, versionado, auditoría | src/modelos/modelo_serializer.py, src/audit/logger.py (parcial) |

---

## Historias de Usuario: Narrativa y Cumplimiento

### HU1: Carga de datos desde CSV y persistencia por backend

Permite importar datasets desde archivos locales, validando estructura y almacenando en el backend configurado (`sqlite` para local o `supabase` en cloud). Implementado en `src/datos/cargador.py` y `pages/Datos/01_Cargar_Datos.py`.

### HU2: Configuración del problema y variables

Selección guiada de variable objetivo y predictores, con validación de tipos y sugerencias. Implementado en `src/datos/cargador.py` y `pages/Datos/04_Configurar_Datos.py`.

### HU3: Validación automática de tipos, fechas y unidades

Detección de inconsistencias y sugerencia de correcciones, con feedback visual. Implementado en `src/datos/validador.py` y `pages/Datos/02_Validar_Datos.py`.

### HU4: Transformación y limpieza de datos

Aplicación de transformaciones, gestión de duplicados y valores nulos, con historial de cambios. Implementado en `src/datos/transformador.py`, `src/datos/limpiador.py`.

### HU5: Análisis de calidad y resumen de datos

Estadísticas descriptivas, visualización de calidad y alertas de problemas. Implementado en `src/datos/analizador.py` y `pages/Datos/03_Analizar_Calidad.py`.

### HU6: Entrenamiento automático de modelos ML

Benchmarking de múltiples modelos, manejo de errores y persistencia de resultados. Implementado en `src/modelos/entrenador.py` y `pages/Machine Learning/05_Entrenar_Modelos.py`.

### HU7: Evaluación detallada de modelos

Métricas completas, validación cruzada y comparación visual. Implementado en `src/modelos/evaluador.py` y `pages/Machine Learning/06_Evaluar_Modelos.py`.

### HU8: Recomendación automática del mejor modelo

Selección basada en criterios personalizables, justificación y persistencia. Implementado en `src/modelos/recomendador.py` y `pages/Machine Learning/08_Recomendar_Modelo.py`.

### HU9: Visualización avanzada y comparación de modelos

Matriz de confusión, curvas ROC/PR, gráficos de residuos y descarga de los gráficos como imagen. Implementado en `src/modelos/graficos_clasificacion.py`, `src/modelos/graficos_regresion.py` y `pages/Machine Learning/06_Evaluar_Modelos.py`.

### HU10: Validación estricta Model-View

Refactorización para separar lógica de negocio (modelos, cálculos, visualizaciones) en `src/modelos/` y presentación/interacción en `src/ui/` y `pages/`. Las capas están descritas en [ARQUITECTURA.md](docs/ARQUITECTURA.md).

### HU11: Curvas de aprendizaje y validación cruzada avanzada

Curvas de aprendizaje y análisis de overfitting/underfitting. Implementado en `src/modelos/validacion_cruzada.py`, `src/modelos/diagnostico_modelo.py` y `pages/Machine Learning/07_Validacion_Cruzada.py`.

### HU12: Interpretabilidad avanzada

Explicaciones automáticas de modelos (SHAP, importancia de variables), visualización y análisis de dependencias. Implementado en `src/modelos/explicador.py` y `pages/Machine Learning/09_Explicar_Modelo.py`.

### HU13: Reportes completos en PDF

Generación de reportes PDF con resultados, gráficos y recomendaciones, guardado en el backend activo y descarga desde la UI. Implementado en `src/reportes/generador.py` y `pages/Reportes/10_Reporte.py`.

### HU14: Optimización automática de hiperparámetros

Búsqueda de hiperparámetros (grid/bayesiana), comparación de resultados y selección óptima. Planificado, todavía no implementado: hoy no hay búsqueda de hiperparámetros.

### HU15: Integración MLOps y versionado de modelos

Seguimiento de experimentos, versionado de modelos y auditoría avanzada. Planificado; hay un avance parcial: los modelos se guardan firmados con sus metadatos (`src/modelos/modelo_serializer.py`) y las acciones se auditan (`src/audit/logger.py`). Faltan el seguimiento de experimentos y el versionado.

---

## Instalación y Ejecución Local

1. **Clonar el repositorio**

   ```bash
   # Clonar el repositorio y acceder al directorio
   git clone https://github.com/arielmiele/analitica-farma.git
   cd analitica-farma
   ```

2. **Crear y activar entorno virtual (recomendado)**

   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # En Windows
   # source .venv/bin/activate  # En Linux/Mac
   ```

3. **Instalar dependencias**

   ```bash
   pip install -r requirements.txt
   ```

4. **Configurar variables de entorno**
  - Solicita acceso a un usuario habilitado. El acceso está restringido y la aplicación no cuenta con gestión de usuarios; solo quienes tengan permisos podrán operar la herramienta.
  - Local: con SQLite (valor por defecto) no requiere servicios externos.
  - Clave de sesión (obligatoria): `[auth] cookie_key` en `.streamlit/secrets.toml` o la variable `AUTH_COOKIE_KEY`. Generarla con `python -c "import secrets; print(secrets.token_urlsafe(32))"`.
  - Firma de los modelos guardados (obligatoria): `[auth] model_key` o `AUTH_MODEL_KEY`, generada igual y distinta de la anterior. Si se cambia, hay que volver a entrenar.
  - Primera ejecución sobre una base sin usuarios: `[auth] admin_password` o `AUTH_ADMIN_PASSWORD`, la contraseña de `admin@analitica-farma.com`.
  - Cloud (Streamlit Community Cloud): usa Supabase; ver «Publicar en Streamlit Community Cloud».

5. **Ejecutar la aplicación**

   ```bash
   streamlit run app.py
   ```

6. **Acceso**
   - Abrir el navegador en la URL que indica Streamlit (por defecto <http://localhost:8501>)

---

## Publicar en Streamlit Community Cloud

El disco de Community Cloud no es permanente, así que allí los datos van a Supabase.

1. **Supabase:** ejecutar `src/database/schema_supabase.sql` en el SQL Editor y crear el bucket privado `datasets` (la última línea del archivo). Sobre un proyecto existente se puede repetir: solo crea lo que falta.
2. **Crear la app** en <https://share.streamlit.io> con la rama `main` y `app.py`. En «Advanced settings» elegir Python 3.13: después no se puede cambiar sin borrar la app.
3. **Secretos:** pegar en «Secrets» las mismas secciones de `.streamlit/secrets.toml.example`, con `DB_BACKEND = "supabase"`, la URL del proyecto y su clave secreta (`sb_secret_...`). `cookie_key` y `model_key` se generan de nuevo, distintas entre sí. `admin_password` solo hace falta si la tabla `usuarios` está vacía.
4. **Acceso:** en «Sharing», limitar la app a personas invitadas. El login no frena los intentos fallidos.

Cada push a `main` actualiza la app publicada. En el plan gratuito, Supabase pausa un proyecto tras unos 7 días sin uso y hay que reactivarlo desde su panel.

---

## Skills de Streamlit para asistentes de código

Opcional. Desde la versión 1.57, Streamlit incluye documentación para asistentes como Claude Code. Se instala una vez por usuario, para todos los proyectos:

```bash
streamlit skills --global
```

La skill queda en la carpeta del usuario (`~/.claude/skills` y `~/.agents/skills`), no en el repositorio, y en cada proyecto usa la documentación del Streamlit instalado allí.

---

## Tests y lint

```bash
pip install -r requirements-dev.txt
pytest          # tests, con datos sintéticos
ruff check .    # lint
```

La CI corre ambos en cada push con Python 3.13.

---

## Notas de Arquitectura y Estructura

- Arquitectura modular por capas: el cálculo está en `src/datos/` y `src/modelos/`, los casos de uso con auditoría en `src/services/`, y la interfaz en `src/ui/` y `pages/`.
- Backend de datos configurable por entorno: SQLite para pruebas locales y Supabase para despliegue en Streamlit Community Cloud.
- El acceso está restringido a usuarios habilitados; aún no existe gestión de usuarios en la aplicación.

---

## Estructura del Proyecto

```text
├── app.py                  # Punto de entrada principal de la app Streamlit y la navegación multipágina
├── requirements.txt        # Dependencias del proyecto
├── README.md               # Este archivo
├── pages/                  # Páginas multipágina de Streamlit (cada funcionalidad principal)
│   ├── 00_Logueo.py        # Página de inicio de sesión
│   ├── Datos/
│   │   ├── 01_Cargar_Datos.py     # Carga de datos desde CSV
│   │   ├── 02_Validar_Datos.py    # Validación de tipos, fechas y unidades
│   │   ├── 03_Analizar_Calidad.py # Análisis de calidad y estadísticas
│   │   └── 04_Configurar_Datos.py # Configuración del problema y variables
│   ├── Machine Learning/
│   │   ├── 05_Entrenar_Modelos.py   # Benchmarking automático de múltiples modelos
│   │   ├── 06_Evaluar_Modelos.py    # Evaluación detallada de los modelos entrenados
│   │   ├── 07_Validacion_Cruzada.py # Validación cruzada y curvas de aprendizaje
│   │   ├── 08_Recomendar_Modelo.py  # Recomendación del mejor modelo según criterios
│   │   └── 09_Explicar_Modelo.py    # Interpretabilidad del modelo
│   └── Reportes/
│       └── 10_Reporte.py
├── src/                    # Código fuente modularizado
│   ├── audit/              # Auditoría: log_audit escribe en la tabla auditoria
│   │   └── logger.py
│   ├── config/             # Configuración centralizada
│   │   ├── __init__.py
│   │   └── ajustes.py      # Backend y credenciales, sin depender de Streamlit
│   ├── datos/              # Carga, limpieza y transformación de datos
│   │   ├── cargador.py     # Carga de datos desde CSV o base de datos
│   │   ├── formateador.py  # Actualización del DataFrame activo
│   │   ├── limpiador.py    # Detección de duplicados
│   │   ├── transformador.py # Transformaciones de datos
│   │   ├── validador.py    # Validación de datos
│   │   └── analizador.py   # Análisis de calidad
│   ├── database/           # Persistencia: SQLite y Supabase con las mismas funciones (backend.py elige)
│   ├── modelos/            # Dominio de ML, sin Streamlit
│   │   ├── configurador.py # Guarda la configuración del problema
│   │   ├── entrenador.py   # Entrenamiento y benchmarking de modelos
│   │   ├── evaluador.py    # Evaluación detallada de modelos
│   │   ├── validacion_cruzada.py, diagnostico_modelo.py # Validación cruzada y curvas de aprendizaje
│   │   ├── recomendador.py # Recomendación del mejor modelo
│   │   ├── explicador.py   # Explicación con SHAP
│   │   └── graficos_*.py, interpretaciones.py # Gráficos y textos de interpretación
│   ├── services/           # Casos de uso: orquestan el dominio, guardan y auditan
│   ├── reportes/           # Reporte PDF
│   │   ├── generador.py    # Arma y guarda el reporte
│   │   └── secciones.py, pdf.py # Secciones y piezas del PDF
│   ├── state/              # Estado de la sesión y reglas del flujo
│   │   ├── estado.py       # Claves de la sesión con nombre e invalidación de lo posterior
│   │   ├── flujo.py        # Los 10 pasos, sus requisitos y qué cuenta como hecho
│   │   ├── secretos.py     # Único lugar que lee st.secrets
│   │   └── session_manager.py # Autenticación y ciclo de la sesión
│   └── ui/                 # Presentación reutilizable de las páginas
│       ├── menu.py         # Menú propio con el progreso, pasos bloqueados y «Continuar»
│       ├── flujo.py        # Encabezado y pie de cada paso
│       ├── bienvenida.py   # Pantalla de inicio
│       ├── progreso.py     # Barra de progreso de los cálculos largos
│       └── confirmacion.py # Diálogo antes de borrar o descartar trabajo
├── tests/                  # pytest, con datos sintéticos
└── docs/                   # Arquitectura, decisiones, registro de cambios y backlog
```

- Las páginas en `pages/` están organizadas en subcarpetas por dominio funcional: Datos, Machine Learning y Reportes.
- El archivo `app.py` registra las páginas y dibuja el menú propio, con el dataset cargado, el progreso y el botón «Continuar».
- El código fuente en `src/` está organizado por dominio; las capas y qué puede importar cada una están en [ARQUITECTURA.md](docs/ARQUITECTURA.md).
- `state` concentra el estado de la sesión y las reglas del flujo; `ui` tiene la presentación que comparten las páginas.

## app.py

`app.py` es el punto de entrada de la aplicación y define:

- La configuración global de Streamlit (`st.set_page_config`).
- El control de sesión para login/logout.
- Las páginas del flujo, registradas con `st.Page` y `st.navigation(..., position="hidden")`: el menú no es el de Streamlit sino uno propio (`src/ui/menu.py`).
- El menú, con el dataset cargado, el progreso y el paso siguiente, dibujado antes de cada página.
- Sin sesión, cualquier dirección interna lleva al login.

Resumen de la navegación:

```python
paginas = {datos.id: st.Page(datos.pagina, title=datos.titulo, url_path=datos.id) for datos in flujo.PASOS}
pg = st.navigation([paginas["inicio"], *paginas_del_flujo], position="hidden")
menu.mostrar(paginas)   # antes de la página: después de un st.stop() ya no se puede dibujar
pg.run()
```

Los pasos, quién necesita a quién y qué cuenta como hecho están en `src/state/flujo.py`; el menú y el encabezado y pie de cada página usan las mismas reglas.

## Flujo de trabajo

La aplicación implementa un flujo guiado de 10 pasos; cada uno es una página:

| Sección | Pasos |
|---|---|
| Datos | 1. Cargar datos · 2. Validar datos · 3. Analizar calidad *(opcional)* · 4. Configurar datos |
| Modelos | 5. Entrenar modelos · 6. Evaluar modelos *(opcional)* · 7. Validación cruzada *(opcional)* · 8. Recomendar modelo · 9. Explicar modelo *(opcional)* |
| Reporte | 10. Generar reporte |

- Un paso queda bloqueado hasta tener hecho el que necesita (por ejemplo, Configurar exige haber pasado por Validar).
- El menú tiene siempre a la vista el botón «Continuar», y cada página termina con «← paso anterior», «paso siguiente →» y un atajo para omitir lo opcional.
- Los cálculos largos (entrenar, validación cruzada, SHAP) muestran una barra de progreso.
- Volver a una página no recalcula: los resultados quedan en la sesión.
- Cargar otro dataset o confirmar otra configuración descarta lo posterior, y la app avisa antes si hay trabajo hecho.

---

## Descripción Detallada de Pantallas y Componentes

A continuación se describe el objetivo, funcionamiento y aspectos técnicos clave de cada pantalla principal de la aplicación, incluyendo el uso de librerías, funciones y el manejo de auditoría, datos y sesión.

### 00_Logueo.py

**Objetivo:**

- Permitir el acceso a la aplicación solo a usuarios habilitados.

**Qué hace y cómo lo hace:**

- Presenta un formulario de login.
- Valida credenciales contra el backend activo (SQLite o Supabase).
- Al autenticar, inicializa el estado de sesión (`SessionManager`).
- Registra el evento de login en la tabla de auditoría (`log_audit`).

**Paquetes y funciones:**

- `streamlit` para UI.
- `streamlit-authenticator` y `src/database/usuarios_db.py` para validar al usuario.
- `src/state/session_manager.py` para manejo de sesión.
- `src/audit/logger.py` para registro de auditoría.

---

### 01_Cargar_Datos.py

**Objetivo:**

- Permitir la carga de datos productivos desde archivos CSV y su persistencia en el backend activo.

**Qué hace y cómo lo hace:**

- Permite seleccionar y cargar archivos locales (CSV).
- Valida la estructura y formato de los datos usando `cargador.py` y `validador.py`.
- Almacena los datos en memoria y en el backend activo (SQLite o Supabase).
- Registra la operación en la tabla de auditoría.

**Paquetes y funciones:**

- `pandas` para manipulación de datos.
- `sqlite3` (local) o `supabase` (cloud) para persistencia de datos.
- `src/datos/cargador.py` para carga y validación inicial.
- `src/audit/logger.py` para auditoría.

---

### 02_Validar_Datos.py

**Objetivo:**

- Validar automáticamente tipos de datos, formatos de fecha y unidades.

**Qué hace y cómo lo hace:**

- Ejecuta validaciones automáticas sobre el dataset cargado.
- Utiliza heurísticas y expresiones regulares para detectar problemas.
- Presenta resultados y sugerencias de corrección al usuario.
- Registra los resultados y acciones en la tabla de auditoría.

**Paquetes y funciones:**

- `pandas`, `re`, `datetime` para validaciones.
- `src/datos/validador.py` para lógica de validación.
- `src/audit/logger.py` para registro de validaciones.

---

### 03_Analizar_Calidad.py

**Objetivo:**

- Analizar la calidad de los datos y mostrar estadísticas descriptivas.

**Qué hace y cómo lo hace:**

- Calcula métricas de calidad (nulos, duplicados, outliers).
- Genera visualizaciones de calidad y alertas.
- Registra el análisis en la tabla de auditoría.

**Paquetes y funciones:**

- `pandas`, `matplotlib`, `seaborn` para análisis y visualización.
- `src/datos/analizador.py` para lógica de análisis.
- `src/audit/logger.py` para auditoría.

---

### 04_Configurar_Datos.py

**Objetivo:**

- Configurar el tipo de problema, variable objetivo y predictores.

**Qué hace y cómo lo hace:**

- Permite seleccionar la variable objetivo y las variables predictoras.
- Valida la selección y sugiere configuraciones óptimas.
- Actualiza el estado de sesión con la configuración.
- Registra la configuración en la tabla de auditoría.

**Paquetes y funciones:**

- `streamlit` para UI.
- `src/datos/cargador.py` para obtención de variables.
- `src/modelos/configurador.py` y `src/state/estado.py` para guardar y recordar la configuración.
- `src/audit/logger.py` para registro.

---

### 05_Entrenar_Modelos.py

**Objetivo:**

- Entrenar y comparar múltiples modelos de machine learning.

**Qué hace y cómo lo hace:**

- Ejecuta benchmarking automático de modelos (clasificación/regresión).
- Utiliza scikit-learn para entrenamiento y comparación.
- Maneja errores y persistencia de resultados en el backend activo (SQLite/Supabase).
- Registra el proceso y resultados en la tabla de auditoría.

**Paquetes y funciones:**

- `scikit-learn`, `pandas` para ML.
- `src/modelos/entrenador.py` para lógica de entrenamiento y `src/services/entrenamiento.py` para guardarlo y auditarlo.
- `src/audit/logger.py` para auditoría.
- `src/state/estado.py` para el estado de los modelos.

---

### 06_Evaluar_Modelos.py

**Objetivo:**

- Evaluar en detalle los modelos entrenados y comparar métricas.

**Qué hace y cómo lo hace:**

- Permite seleccionar modelos entrenados y visualizar métricas avanzadas.
- Genera gráficos comparativos y tablas de métricas.
- Permite cargar evaluaciones anteriores desde el backend activo.
- Registra la evaluación en la tabla de auditoría.

**Paquetes y funciones:**

- `scikit-learn`, `matplotlib`, `seaborn` para métricas y visualización.
- `src/modelos/evaluador.py` para lógica de evaluación.
- `src/audit/logger.py` para auditoría.

---

### 07_Validacion_Cruzada.py

**Objetivo:**

- Realizar validación cruzada y análisis de curvas de aprendizaje.

**Qué hace y cómo lo hace:**

- Ejecuta validación cruzada sobre los modelos seleccionados.
- Genera curvas de aprendizaje y análisis de overfitting/underfitting.
- Presenta resultados visuales y recomendaciones.
- Registra el proceso en la tabla de auditoría.

**Paquetes y funciones:**

- `scikit-learn` para validación cruzada.
- `matplotlib`, `seaborn` para visualización.
- `src/modelos/validacion_cruzada.py` y `src/modelos/diagnostico_modelo.py` para la lógica, y `src/ui/validacion_cruzada/` para la presentación.
- `src/audit/logger.py` para auditoría.

---

### 08_Recomendar_Modelo.py

**Objetivo:**

- Recomendar automáticamente el mejor modelo según criterios definidos.

**Qué hace y cómo lo hace:**

- Evalúa los modelos entrenados según criterios seleccionados (accuracy, F1, R2, etc.).
- Presenta la recomendación y justificación al usuario.
- Permite guardar la selección en el backend activo y registrar la decisión.

**Paquetes y funciones:**

- `src/modelos/recomendador.py` para lógica de recomendación.
- `src/audit/logger.py` para registro de la recomendación.
- `src/state/estado.py` para recordar el modelo elegido durante la sesión.

---

### 09_Explicar_Modelo.py

**Objetivo:**

- Proveer interpretabilidad avanzada de los modelos (SHAP, importancia de variables).

**Qué hace y cómo lo hace:**

- Calcula e interpreta la importancia de variables y valores SHAP.
- Genera visualizaciones explicativas.
- Presenta análisis de dependencias y justificaciones.
- Registra el análisis en la tabla de auditoría.

**Paquetes y funciones:**

- `shap`, `matplotlib`, `seaborn` para interpretabilidad y visualización.
- `src/modelos/explicador.py` para la lógica y `src/ui/explicacion.py` para los gráficos.
- `src/audit/logger.py` para auditoría.

---

### 10_Reporte.py

**Objetivo:**

- Generar y descargar el reporte completo en PDF.

**Qué hace y cómo lo hace:**

- Compila resultados, gráficos y recomendaciones en un reporte estructurado.
- Permite descargar el reporte y lo almacena en el backend activo.
- Registra la generación en la tabla de auditoría.

**Paquetes y funciones:**

- `fpdf2`, `matplotlib` para generación del PDF.
- `src/reportes/generador.py` para lógica de reporte.
- `src/audit/logger.py` para auditoría.

---

## Manejo de Auditoría, Datos y Sesión

- **Auditoría:** Todas las acciones relevantes (login, carga, validación, entrenamiento, selección, reporte) se registran mediante `log_audit` (`src/audit/logger.py`) en la tabla `auditoria` del backend activo, con usuario, acción, entidad, fecha en UTC y detalles. La tabla solo admite altas. El contrato está en [ARQUITECTURA.md](docs/ARQUITECTURA.md).
- **Almacenamiento/Lectura de Datos:** La persistencia y consulta de datos se realiza con backend configurable: SQLite para entorno local y Supabase para cloud.
- **Gestión de Sesión:** `src/state/session_manager.py` maneja el login y el ciclo de la sesión. El resto (datos, configuración, modelos, progreso) se guarda en la sesión de Streamlit con claves con nombre en `src/state/estado.py`, que también descarta lo que deja de valer cuando cambia algo anterior. La sesión no sobrevive a recargar el navegador.

---

## Estructura de Base de Datos y Uso en la Aplicación

La aplicación utiliza un backend seleccionable por entorno mediante `DB_BACKEND`:

- `sqlite` (default): orientado a pruebas locales y desarrollo.
- `supabase`: orientado a despliegue en Streamlit Community Cloud.

### Tablas lógicas principales

La capa de datos mantiene la misma estructura funcional en ambos backends:

- `usuarios`: usuarios habilitados, roles y hash de credenciales.
- `sesiones`: trazabilidad de sesiones de usuario.
- `auditoria`: registro de acciones relevantes del flujo.
- `datasets`: metadatos de datasets cargados.
- `configuraciones_modelo`: configuración de target/predictores/parámetros.
- `benchmarking_modelos`: resultados de entrenamiento y benchmarking.
- `selecciones_modelo`: modelo elegido para cada entrenamiento.
- `reportes`: metadatos de reportes generados.
- `historial_ejecuciones`: resumen de ejecuciones para análisis posterior.

### Persistencia de datasets

- En SQLite: los datasets se guardan como archivos Parquet en `data/datasets/` y se referencian desde la tabla `datasets`.
- En Supabase: los datasets se guardan en Storage (bucket `datasets`) y se referencian desde la tabla `datasets`.

### Flujo operativo

- El backend se resuelve en tiempo de ejecución desde `st.secrets` o variables de entorno.
- El resto de módulos de negocio no cambia su API pública; la capa `src/database/` abstrae la implementación concreta.
- Esto permite correr localmente sin infraestructura externa y desplegar en cloud con persistencia remota.

---
