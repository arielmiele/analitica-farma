# Arquitectura

Proyecto final de Licenciatura (aprobado), en refactor incremental. Este documento describe cómo está organizado el sistema, hacia dónde se lo lleva y qué brechas quedan. Se ajusta cuando un issue cambia una capa o cierra una brecha.

## En dos minutos

Aplicación Streamlit. El usuario inicia sesión, carga un CSV, lo valida y configura el problema (variable objetivo y predictoras), entrena un benchmarking de modelos de scikit-learn, los evalúa, recibe una recomendación, los explica y genera un reporte PDF. Cada acción relevante deja una fila en la tabla `auditoria`. La persistencia usa SQLite (por defecto) o Supabase.

## Lo que funciona y se conserva

- Carpetas por dominio: `src/datos`, `src/modelos`, `src/database`, `src/audit`, `src/ui`, `src/state`, `src/reportes`.
- Contraseñas con bcrypt y navegación centralizada con `st.navigation` desde `app.py`.
- Esquema SQL definido para ambos backends, con las mismas 8 tablas.

## Capas

Las dependencias solo van hacia abajo. No se renombran carpetas: cada una se asigna a una capa.

| Capa | Contenido | Carpetas | Puede importar |
|---|---|---|---|
| UI | Páginas, componentes, estado de sesión, autenticación | `app.py`, `pages/`, `src/ui/`, `src/state/` | Servicios, dominio |
| Servicios | Casos de uso que orquestan dominio y persistencia y emiten la auditoría | `src/services/` (se crea en #10), `src/reportes/` | Dominio, persistencia |
| Dominio | Funciones puras sobre DataFrames y modelos: validar, limpiar, transformar, métricas, entrenamiento | `src/datos/`, `src/modelos/` (cálculo) | Solo el propio dominio |
| Persistencia | Repositorios SQLite y Supabase, auditoría, artefactos de modelo | `src/database/`, `src/audit/` | Nada de UI |
| Base | Configuración y errores comunes | `src/config/`, `src/errores.py` | Nada del proyecto |

Todas las capas pueden importar la base.

Reglas:
- `import streamlit` solo existe en la capa UI. `st.secrets` se lee solo en `src/state/secretos.py`.
- La configuración de la base de datos se carga al arrancar: `app.py` la pasa de `st.secrets` a `src/config/ajustes.py`, y lo que no esté allí sale de las variables de entorno.
- Excepción temporal: `src/state/session_manager.py` importa `sesiones_db` (se mueve a un servicio en #10).
- El dominio no importa persistencia ni auditoría: audita el servicio.
- Solo `src/database/` abre conexiones `sqlite3` o decide el backend.

## Flujo de datos

1. `01_Cargar_Datos` lee el CSV y deja el DataFrame en el estado de sesión.
2. `02`, `03` y `04` validan, analizan y configuran. La configuración se guarda en `configuraciones_modelo`.
3. `05_Entrenar_Modelos` guarda el benchmarking en `benchmarking_modelos.resultados_completos`, que incluye los modelos serializados (joblib en base64).
4. `06` a `09` leen esos resultados. `10_Reporte` genera el PDF.
5. La auditoría atraviesa todos los pasos. Los datasets persistidos se guardan como parquet con nombre UUID en `data/datasets/`.

## Persistencia

Dos backends, elegidos con `DB_BACKEND`. Cada módulo de `src/database/` implementa ambos con los mismos argumentos, y solo `backend.elegir` decide cuál se usa. SQLite es el principal; Supabase se prueba con un doble y se revisa antes de desplegar. El esquema está definido dos veces (`init_db.py` y `schema_supabase.sql`) con las mismas 8 tablas: `usuarios`, `sesiones`, `datasets`, `configuraciones_modelo`, `benchmarking_modelos`, `reportes`, `auditoria`, `historial_ejecuciones`. Diferencias conocidas: `auditoria.fecha` (texto en SQLite, `TIMESTAMPTZ` en Supabase; ambas reciben UTC) y `resultados_completos` (`TEXT` frente a `JSONB`). Un test verifica que las tablas y columnas no diverjan.

## Contrato de auditoría

`log_audit(*, usuario, accion, entidad, id_entidad, detalles, id_sesion=None)`. Solo admite argumentos por nombre: una llamada posicional falla con `TypeError`.

| Campo | Significado |
|---|---|
| `usuario` | Id del usuario, o `sistema` si no hay usuario |
| `accion` | Evento con guiones bajos, en mayúsculas salvo en `limpiador` y `formateador`; los fallos suelen empezar con `ERROR_` |
| `entidad` | Módulo que emite el evento (ver excepciones abajo) |
| `id_entidad` | Objeto afectado (archivo, id de benchmarking) |
| `detalles` | Contexto en texto libre |
| `fecha` | UTC, `AAAA-MM-DDTHH:MM:SS+00:00`; la genera `auditoria_db` |
| `id_sesion` | Sesión de la aplicación, opcional |

`log_audit` es el único camino de escritura. Si falla, el flujo continúa y el evento completo queda en stderr, con el error (logger `auditoria`).

La tabla solo admite altas: unos triggers impiden `UPDATE` y `DELETE` en ambos backends, y `TRUNCATE` en Supabase. Protege de errores de la aplicación; quien administra la base puede quitarlos.

### Quién emite cada acción

| Emisor | Acciones |
|---|---|
| `00_Logueo` | `LOGIN_*` |
| `01_Cargar_Datos`, `cargador` | `CARGA_*`, `VALIDACION_*`, `GUARDAR_DATASET`, `ELIMINAR_DATASET` |
| `02_Validar_Datos`, `validador`, `transformador`, `limpiador`, `formateador` | validación, corrección de tipos, fechas y duplicados |
| `03_Analizar_Calidad`, `analizador` | `EDA_*`, `ERROR_*` |
| `04_Configurar_Datos`, `configurador` | selección del problema y las variables, `*_CONFIGURACION` |
| `05_Entrenar_Modelos`, `entrenador`, `preprocesamiento`, `modelo_serializer` | `*_BENCHMARKING`, `*_ENTRENAMIENTO*`, preprocesamiento, `*SERIALIZ*` |
| `06_Evaluar_Modelos`, `evaluador`, `graficos_clasificacion`, `graficos_regresion` | cálculo de métricas y gráficos, `*_OK`, `ERROR_*`, `WARNING_*` |
| `07_Validacion_Cruzada`, `validacion_cruzada`, `diagnostico_modelo`, `src/ui/validacion_cruzada` | validación cruzada y diagnóstico |
| `08_Recomendar_Modelo`, `recomendador` | recomendación y selección de modelo |
| `09_Explicar_Modelo`, `explicador` | explicación SHAP |
| `10_Reporte`, `reportes/pdf` | `GENERAR_REPORTE`, `ERROR_REPORTE`, `ERROR_GUARDAR_REPORTE`, `ERROR_GRAFICO_REPORTE` |

Excepciones en `entidad`: `01_Cargar_Datos` guarda el nombre del archivo o del dataset, el login exitoso guarda `USUARIO`, y `04_Configurar_Datos` usa `entrenar_modelos` al navegar. Desde #11 algunos módulos conservan el nombre de `entidad` de su archivo de origen: `preprocesamiento` usa `entrenador`, los gráficos `visualizador` y `reportes/pdf` `generador`.

### Fechas anteriores a #2 y #12

En SQLite las filas viejas (de `auditoria` antes de #2, del resto antes de #12) tienen la hora local sin zona (`AAAA-MM-DD HH:MM:SS`) y no se modifican. Las nuevas se distinguen por el `+00:00`.

### Filas anteriores a #1

Antes de #1, 42 llamadas guardaban los campos cruzados. Esas filas no se modifican. Se reconocen y se leen así:

```sql
-- SQLite; en PostgreSQL usar strpos en lugar de instr
SELECT usuario AS id_sesion, accion AS usuario, entidad AS accion,
       id_entidad AS entidad, detalles, fecha
FROM auditoria
WHERE id_sesion IS NULL AND entidad = upper(entidad) AND instr(entidad, '_') > 0;
```

## Brechas conocidas

Al cerrar el issue se borra la fila.

| Brecha | Issue |
|---|---|
| Cómputo de negocio y función cacheada con efectos secundarios en las páginas 05, 06 y 08 | #10 |
| `06_Evaluar_Modelos` supera 600 líneas | #10 |

## Reglas para código nuevo

- No devolver `None` ni datos vacíos para indicar un error: lanzar `ErrorDeOperacion` (`src/errores.py`) con un mensaje que la página pueda mostrar. Vacío significa «no hay datos».
- Un `except` que no relanza ni informa solo vale en dos casos, con comentario: fallo esperado, con tipo específico y una alternativa válida; o tarea secundaria que no debe cortar el trabajo, y entonces deja rastro.
- Sin `st.cache_data` en funciones que auditan o leen la sesión.
- Estimadores de scikit-learn: copias nuevas en cada entrenamiento. Fechas en UTC.
- Ninguna función de `pages/` con complejidad mayor que 15; ningún módulo con más de 600 líneas.
- Una dependencia nueva requiere una entrada en [DECISIONES.md](DECISIONES.md).