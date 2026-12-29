# analitica-farma

Aplicación Streamlit para analizar datos de procesos farmacéuticos: valida un CSV, entrena y compara modelos de machine learning, explica el elegido, genera un reporte PDF y predice con datos nuevos. Cada acción relevante queda registrada en una tabla de auditoría.

Proyecto final de Licenciatura, aprobado.

## Qué hace

Un flujo guiado de 11 pasos. Cada paso se habilita cuando está hecho el que necesita.

| Sección | Pasos |
|---|---|
| Datos | 1. Cargar datos · 2. Validar datos · 3. Analizar calidad *(opcional)* · 4. Configurar datos |
| Modelos | 5. Entrenar modelos · 6. Evaluar modelos *(opcional)* · 7. Validación cruzada *(opcional)* · 8. Recomendar modelo · 9. Explicar modelo *(opcional)* |
| Reporte | 10. Generar reporte |
| Predicción | 11. Predecir con datos nuevos *(opcional)* |

- **Datos:** CSV de hasta 200 MB; detección de problemas de tipos, fechas y duplicados, con correcciones.
- **Modelos:** clasificación (8 algoritmos) o regresión (10) con scikit-learn; métricas, matriz de confusión, curvas ROC y Precision-Recall, residuos, validación cruzada y curvas de aprendizaje.
- **Decisión:** recomendación según el criterio que se elija y explicación con SHAP.
- **Reporte:** PDF con calidad de datos, modelos evaluados, modelo elegido, interpretabilidad y conclusiones.
- **Predicción:** aplica el modelo elegido a un CSV nuevo; el resultado se descarga con el motivo de cada fila dudosa o sin predicción.

Cambiar el dataset o la configuración descarta lo que se hizo después, y la aplicación avisa antes.

## Usuarios

No hay registro abierto: las cuentas las crea un administrador.

- **Usuarios** *(solo administradores)*: crear cuentas, activarlas o desactivarlas, cambiar su rol (`admin` o `usuario`) y restablecer su contraseña. Nadie gestiona su propia cuenta y las cuentas no se borran.
- **Mi cuenta:** cambiar la propia contraseña, de 12 caracteres como mínimo.

Al crear una cuenta o restablecer su contraseña, la aplicación genera una temporal y la muestra una sola vez. Quien entra con ella tiene que cambiarla antes de seguir.

## Cómo correrlo

Con Python 3.13. Por defecto usa SQLite y no necesita servicios externos.

```bash
git clone https://github.com/arielmiele/analitica-farma.git
cd analitica-farma
python -m venv .venv
.venv\Scripts\activate        # Linux y macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Copiar `.streamlit/secrets.toml.example` como `.streamlit/secrets.toml` y completar la sección `[auth]`:

| Secreto | Para qué | Variable de entorno equivalente |
|---|---|---|
| `cookie_key` | Sesión. Obligatorio | `AUTH_COOKIE_KEY` |
| `model_key` | Firma de los modelos guardados. Obligatorio y distinto del anterior; si cambia, hay que volver a entrenar | `AUTH_MODEL_KEY` |
| `admin_password` | Contraseña del administrador inicial. Solo se usa si la base no tiene usuarios | `AUTH_ADMIN_PASSWORD` |

Cada clave se genera con `python -c "import secrets; print(secrets.token_urlsafe(32))"`.

```bash
streamlit run app.py
```

El primer ingreso es con `admin@analitica-farma.com` y la contraseña de `admin_password`. Las demás cuentas se crean desde «Usuarios».

## Publicar en Streamlit Community Cloud

El disco de Community Cloud no es permanente, así que allí los datos van a Supabase.

1. **Supabase:** ejecutar `src/database/schema_supabase.sql` en el SQL Editor y crear el bucket privado `datasets` (la última línea del archivo). Sobre un proyecto existente se puede repetir: solo crea lo que falta.
2. **Crear la app** en <https://share.streamlit.io> con la rama `main` y `app.py`. En «Advanced settings» elegir Python 3.13: después no se puede cambiar sin borrar la app.
3. **Secretos:** pegar en «Secrets» las mismas secciones del archivo de ejemplo, con `DB_BACKEND = "supabase"`, la URL del proyecto y su clave secreta (`sb_secret_...`). `cookie_key` y `model_key` se generan de nuevo.
4. **Acceso:** en «Sharing», limitar la app a personas invitadas. El login no frena los intentos fallidos.

Cada push a `main` actualiza la app publicada. En el plan gratuito, Supabase pausa un proyecto tras unos 7 días sin uso y hay que reactivarlo desde su panel.

## Tests y lint

```bash
pip install -r requirements-dev.txt
pytest          # con datos sintéticos
ruff check .
```

La CI corre ambos en cada push.

## Estructura

```text
app.py          Punto de entrada: navegación y menú
pages/          Una página por paso, más el login y las de cuentas
src/
  ui/           Presentación que usan las páginas
  state/        Estado de la sesión y reglas del flujo
  services/     Casos de uso: orquestan, guardan y auditan
  datos/        Carga, validación y transformación
  modelos/      Entrenamiento, evaluación y explicación, sin Streamlit
  reportes/     Reporte PDF
  database/     SQLite y Supabase con las mismas funciones
  audit/        Registro de auditoría
  config/       Configuración, sin Streamlit
tests/
docs/
```

## Historias de usuario

| HU | Descripción | Estado |
|---|---|---|
| HU1 | Carga de datos desde CSV y persistencia | Implementada |
| HU2 | Configuración del problema y las variables | Implementada |
| HU3 | Validación automática de tipos y fechas | Implementada |
| HU4 | Corrección de datos y gestión de duplicados | Implementada |
| HU5 | Análisis de calidad y resumen de datos | Implementada |
| HU6 | Entrenamiento automático de modelos | Implementada |
| HU7 | Evaluación detallada de modelos | Implementada |
| HU8 | Recomendación del mejor modelo | Implementada |
| HU9 | Visualización y comparación de modelos | Implementada |
| HU10 | Separación entre lógica de negocio e interfaz | Implementada |
| HU11 | Curvas de aprendizaje y validación cruzada | Implementada |
| HU12 | Interpretabilidad con SHAP | Implementada |
| HU13 | Reporte completo en PDF | Implementada |
| HU14 | Optimización de hiperparámetros | No implementada |
| HU15 | MLOps y versionado de modelos | Parcial: modelos firmados con sus metadatos y auditoría; sin seguimiento de experimentos ni versionado |

## Documentación

- [Arquitectura](docs/ARQUITECTURA.md): capas, flujo de datos, auditoría y límites conocidos.
- [Decisiones](docs/DECISIONES.md): qué se eligió, qué se descartó y por qué.
- [Registro de cambios](docs/REFACTOR.md): cómo se refactorizó, tarea por tarea.
- [Histórico](docs/historico/): la auditoría inicial y los backlogs cerrados.

## Licencia

[MIT](LICENSE).
