# Arquitectura

Proyecto final de Licenciatura (aprobado), en refactor incremental. Este documento describe cómo está organizado el sistema, hacia dónde se lo lleva y qué brechas quedan. Se ajusta cuando un issue cambia una capa o cierra una brecha.

## En dos minutos

Aplicación Streamlit. El usuario inicia sesión, carga un CSV, lo valida y configura el problema (variable objetivo y predictoras), entrena un benchmarking de modelos de scikit-learn, los evalúa, recibe una recomendación, los explica y genera un reporte PDF. Cada acción relevante deja una fila en la tabla `auditoria`. La persistencia usa SQLite (por defecto) o Supabase.

## Lo que funciona y se conserva

- Carpetas por dominio: `src/datos`, `src/modelos`, `src/database`, `src/audit`, `src/ui`, `src/state`, `src/seguridad`, `src/reportes`.
- Contraseñas con bcrypt y navegación centralizada con `st.navigation` desde `app.py`.
- Esquema SQL definido para ambos backends, con las mismas 8 tablas.

## Capas

Las dependencias solo van hacia abajo. No se renombran carpetas: cada una se asigna a una capa.

| Capa | Contenido | Carpetas | Puede importar |
|---|---|---|---|
| UI | Páginas, componentes, estado de sesión, autenticación | `app.py`, `pages/`, `src/ui/`, `src/state/`, `src/seguridad/` | Servicios, dominio |
| Servicios | Casos de uso que orquestan dominio y persistencia y emiten la auditoría | `src/services/` (se crea en #10), `src/reportes/` | Dominio, persistencia |
| Dominio | Funciones puras sobre DataFrames y modelos: validar, limpiar, transformar, métricas, entrenamiento | `src/datos/`, `src/modelos/` (cálculo) | Solo el propio dominio |
| Persistencia | Repositorios SQLite y Supabase, auditoría, artefactos de modelo | `src/database/`, `src/audit/` | Nada de UI |

Reglas:
- `import streamlit` solo existe en la capa UI. `st.secrets` se lee en un único adaptador.
- El dominio no importa persistencia ni auditoría: audita el servicio.
- Solo `src/database/` abre conexiones `sqlite3` o decide el backend.

## Flujo de datos

1. `01_Cargar_Datos` lee el CSV y deja el DataFrame en el estado de sesión.
2. `02`, `03` y `04` validan, analizan y configuran. La configuración se guarda en `configuraciones_modelo`.
3. `05_Entrenar_Modelos` guarda el benchmarking en `benchmarking_modelos.resultados_completos`, que incluye los modelos serializados (joblib en base64).
4. `06` a `09` leen esos resultados. `10_Reporte` genera el PDF.
5. La auditoría atraviesa todos los pasos. Los datasets persistidos se guardan como parquet con nombre UUID en `data/datasets/`.

## Persistencia

Dos backends, elegidos con `DB_BACKEND`. Cada módulo de `src/database/` implementa ambos. El esquema está definido dos veces (`init_db.py` y `schema_supabase.sql`) con las mismas 8 tablas: `usuarios`, `sesiones`, `datasets`, `configuraciones_modelo`, `benchmarking_modelos`, `reportes`, `auditoria`, `historial_ejecuciones`. Diferencias conocidas: `auditoria.fecha` (texto local en SQLite, `TIMESTAMPTZ` en Supabase; #2 las unifica en UTC) y `resultados_completos` (`TEXT` frente a `JSONB`). Un test (#12) verifica que los esquemas no diverjan.

## Contrato de auditoría

`log_audit(*, usuario, accion, entidad, id_entidad, detalles, id_sesion=None)`. Solo admite argumentos por nombre: una llamada posicional falla con `TypeError`.

| Campo | Significado |
|---|---|
| `usuario` | Id del usuario, o `sistema` si no hay usuario |
| `accion` | Evento en mayúsculas con guiones bajos; los fallos empiezan con `ERROR_` |
| `entidad` | Módulo que emite el evento |
| `id_entidad` | Objeto afectado (archivo, id de benchmarking) |
| `detalles` | Contexto en texto libre |
| `fecha` | Objetivo (#2): UTC con el mismo formato en ambos backends |
| `id_sesion` | Sesión de la aplicación, opcional |

Si falla la escritura, el flujo continúa y el fallo deja un rastro visible (#2). 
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
| `cargador.py` y `formateador.py` importan Streamlit; `st.secrets` se lee desde persistencia | #8 |
| Estado de sesión: 38 claves, 210 accesos directos en páginas, claves duplicadas | #9 |
| Cómputo de negocio y función cacheada con efectos secundarios en las páginas 05, 06 y 08 | #10 |
| `evaluador.py` usa `sqlite3` y `matplotlib`; cinco módulos superan 600 líneas | #11 |
| 22 puntos de despacho de backend en 7 módulos; 21 sitios abren conexión SQLite | #12 |
| Modelos guardados sin hash ni versión de scikit-learn | #13 |
| Escalado antes de la validación cruzada, partición sin estratificar, semilla repetida, estimadores globales | #14 |
| 28 funciones sin referencias | #6 |

## Reglas para código nuevo

- Sin `except` que trague la excepción; si es deliberado, un comentario lo justifica. No devolver `None` para indicar un error.
- Sin `st.cache_data` en funciones que auditan o leen la sesión.
- Estimadores de scikit-learn: copias nuevas en cada entrenamiento. Fechas en UTC.
- Ninguna función de `pages/` con complejidad mayor que 15; ningún módulo con más de 600 líneas.
- Una dependencia nueva requiere una entrada en [DECISIONES.md](DECISIONES.md).