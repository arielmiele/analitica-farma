# Arquitectura

Proyecto final de Licenciatura (aprobado). Este documento describe cómo está organizado el sistema y qué límites tiene. Se ajusta cuando un cambio toca una capa o un límite.

## En dos minutos

Aplicación Streamlit. El usuario inicia sesión, carga un CSV, lo valida y configura el problema (variable objetivo y predictoras), entrena un benchmarking de modelos de scikit-learn, los evalúa, recibe una recomendación, los explica, genera un reporte PDF y puede predecir con un CSV nuevo. Cada acción relevante deja una fila en la tabla `auditoria`. La persistencia usa SQLite (por defecto) o Supabase.

## Lo que funciona y se conserva

- Carpetas por dominio: `src/datos`, `src/modelos`, `src/database`, `src/audit`, `src/ui`, `src/state`, `src/reportes`.
- Contraseñas con bcrypt y navegación centralizada con `st.navigation` desde `app.py`.
- Esquema SQL definido para ambos backends, con las mismas 9 tablas.

## Capas

Las dependencias solo van hacia abajo. No se renombran carpetas: cada una se asigna a una capa.

| Capa | Contenido | Carpetas | Puede importar |
| --- | --- | --- | --- |
| UI | Páginas, componentes, estado de sesión, autenticación | `app.py`, `pages/`, `src/ui/`, `src/state/` | Servicios, dominio |
| Servicios | Casos de uso que orquestan dominio y persistencia y emiten la auditoría | `src/services/`, `src/reportes/` | Dominio, persistencia |
| Dominio | Funciones puras sobre DataFrames y modelos: validar, limpiar, transformar, métricas, entrenamiento | `src/datos/`, `src/modelos/` (cálculo) | Solo el propio dominio |
| Persistencia | Repositorios SQLite y Supabase, auditoría, artefactos de modelo | `src/database/`, `src/audit/` | Nada de UI |
| Base | Configuración y errores comunes | `src/config/`, `src/errores.py` | Nada del proyecto |

Todas las capas pueden importar la base.

Reglas:

- `import streamlit` solo existe en la capa UI. `st.secrets` se lee solo en `src/state/secretos.py`.
- La configuración de la base de datos se carga al arrancar: `app.py` la pasa de `st.secrets` a `src/config/ajustes.py`, y lo que no esté allí sale de las variables de entorno.
- El dominio no importa persistencia ni auditoría: audita el servicio.
- Solo `src/database/` abre conexiones `sqlite3` o decide el backend.

## Flujo de datos

1. `01_Cargar_Datos` lee el CSV y deja el DataFrame en el estado de sesión.
2. `02`, `03` y `04` validan, analizan y configuran. La configuración se guarda en `configuraciones_modelo`.
3. `05_Entrenar_Modelos` entrena solo al pulsar «Iniciar entrenamiento» (`services/entrenamiento`, sin caché) y guarda el benchmarking en `benchmarking_modelos.resultados_completos`, que incluye los modelos serializados (joblib en base64; cada uno es un `Pipeline` de imputación, escalado y estimador) y la huella de los datos: solo se recupera con los mismos datos y configuración. Las predictoras se ordenan por nombre antes de entrenar: el orden en que se eligen no cambia el resultado. Los modelos se ordenan por validación cruzada y los datos de prueba solo informan (`src/modelos/criterios.py`); `ficha` guarda la semilla, las versiones y el tratamiento de fechas con que se entrenó, para el reporte (`src/modelos/reproducibilidad.py`). `regla_orden` guarda con qué métrica, y los entrenamientos que no la tienen son anteriores y conservan su orden por accuracy o R² de prueba. El mejor modelo va una sola vez, en `modelos_exitosos`. Si no se puede guardar, los resultados siguen en la sesión sin `id` y con un aviso.
4. `06` a `09` leen esos resultados de la sesión, no de la base. El modelo que se elige en `08` se guarda en `selecciones_modelo` y vuelve con su entrenamiento. `10_Reporte` genera el PDF y guarda en `reportes` sus métricas y el id del entrenamiento, sin datos ni modelos.
5. `11_Predecir` aplica el modelo elegido a un CSV nuevo. `codificacion`, guardada con el entrenamiento, dice el tipo, el formato de fecha y las categorías de cada predictora: el archivo se lee como texto y no se deduce nada de él. Un cambio en `preprocesamiento.preparar_datos_para_ml` hay que repetirlo en `src/modelos/codificacion.py`; un test compara las dos matrices. Las predicciones quedan en la sesión, no en la base.
6. La auditoría atraviesa todos los pasos. Los datasets persistidos se guardan como parquet con nombre UUID en `data/datasets/`.

Los cálculos largos (benchmarking, validación cruzada y SHAP) reciben un `al_avanzar(hecho, total, texto)` opcional: el dominio informa su avance sin importar Streamlit y la UI lo conecta a una barra (`src/ui/progreso.py`). Sin ese argumento se comportan igual que antes y la auditoría no cambia.

## Navegación y estado de la sesión

`app.py` registra todas las páginas con `st.navigation(..., position="hidden")` y dibuja un menú propio (`src/ui/menu.py`) antes de ejecutar la página. Si no hay sesión, las direcciones internas llevan al login. Con una contraseña temporal (`usuarios.debe_cambiar_password`) solo se registra «Mi cuenta» (`pages/Cuenta/`), y cualquier otra dirección lleva ahí. «Usuarios» se registra y se enlaza solo si el rol es `admin`; eso no es la protección: `services/usuarios` comprueba en la base, en cada acción, que quien actúa sea un administrador activo.

| Pieza | Qué hace |
| --- | --- |
| `src/state/flujo.py` | Los 11 pasos, qué paso necesita a cuál, cuáles son opcionales y qué cuenta como hecho (`hecho`, `faltante`, `siguiente`, `trabajo_hecho_desde`). Es la única fuente: la usan el menú, el encabezado y los avisos de descarte |
| `src/ui/menu.py` | Menú con el progreso, los pasos bloqueados y el botón «Continuar» siempre a la vista; la cuenta y la salida, en un desplegable con el nombre de quien está conectado. Compacto para entrar sin scroll en una notebook, con más separación en ventanas altas |
| `src/ui/flujo.py` | `abrir_paso` (título, posición y bloqueo si falta el paso previo) y `cerrar_paso` (pie con «← anterior», «siguiente →» y «Omitir lo opcional») en cada página |
| `src/ui/pestanas.py` | Pestañas que dibujan solo la visible. Un control dentro de una necesita `key` y `persist_state` para conservar su valor al cambiar de pestaña |
| `src/ui/graficos.py` | Muestra los gráficos: `mostrar_figura` los de Plotly, que toman los colores del tema (`.streamlit/config.toml`), y `mostrar_imagen` los de SHAP. Las series usan la paleta de `src/modelos/estilo_graficos.py` |
| `src/ui/progreso.py`, `src/ui/confirmacion.py` | Barra de progreso de los cálculos largos y diálogo antes de borrar o descartar |
| `src/state/estado.py` | Claves de la sesión con nombre (`estado.df`, `estado.variables_predictoras`, …). `invalidar(desde)` descarta lo que dependía de lo que cambió |

Si un modelo está sobreajustado o subajustado lo decide `src/modelos/diagnostico_ajuste.py`, con sus umbrales; Validación cruzada solo lo muestra.

Como `app.py` redibuja cuando cambia el menú, un mensaje que tenga que verse se deja con `estado.guardar_aviso` y se dibuja con `mostrar_avisos` (`src/ui/avisos.py`): lo mostrado se repone antes de ese redibujo.

Orden de dependencias de `invalidar`: `datos` → `configuracion` → `entrenamiento` → `modelo` → `explicacion`; cada nivel borra lo suyo y lo de los siguientes.

Configurar edita sobre `borrador_tipo`, `borrador_objetivo` y `borrador_predictoras`; `tipo_problema`, `variable_objetivo` y `variables_predictoras` solo cambian al confirmar (`confirmar_configuracion`) o al entrenar con esa misma configuración, así que el resto de la app no ve una edición a medias.

Claves que sostienen que los resultados sobrevivan a navegar: `calidad_datos` (resumen para el reporte, una vez por dataset), `configuracion_confirmada` (con qué configuración valen los modelos), `resultados_benchmarking`, `validacion_cruzada` (resultado por modelo), `explicacion_vista` (lo que se dibuja en Explicar), `predicciones` (las últimas, hasta cambiar de modelo) y `pasos_vistos` (Evaluar y Validación cruzada, que no dejan otro rastro). Las páginas dibujan siempre desde esas claves: volver a una página no recalcula ni repite la auditoría. Lo que se audita en cada dibujo se anota con `estado.primera_vez` (una vez por sesión) o `primera_vez_con_estos_datos` (se olvida al cambiar los datos).

## Persistencia

Dos backends, elegidos con `DB_BACKEND`. Cada módulo de `src/database/` implementa ambos con los mismos argumentos,
y solo `backend.elegir` decide cuál se usa. SQLite es el principal; Supabase se prueba con un doble y se revisa antes de desplegar.
El esquema está definido dos veces (`init_db.py` y `schema_supabase.sql`) con las mismas 9 tablas: `usuarios`, `sesiones`,
`datasets`, `configuraciones_modelo`, `benchmarking_modelos`, `selecciones_modelo`, `reportes`, `auditoria`,
`historial_ejecuciones`. Diferencias conocidas: `auditoria.fecha` (texto en SQLite, `TIMESTAMPTZ` en Supabase; ambas reciben UTC)
y `resultados_completos` (`TEXT` frente a `JSONB`). Un test verifica que las tablas y columnas no diverjan.

## Contrato de auditoría

`log_audit(*, usuario, accion, entidad, id_entidad, detalles, id_sesion=None)`. Solo admite argumentos por nombre: una llamada posicional falla con `TypeError`.

| Campo | Significado |
| --- | --- |
| `usuario` | Id del usuario (antes del login, `anonimo`) |
| `accion` | Evento con guiones bajos, en mayúsculas (las filas anteriores a PEN-5 de `limpiador` y `formateador` están en minúsculas); los fallos suelen empezar con `ERROR_` |
| `entidad` | Módulo que emite el evento (ver excepciones abajo) |
| `id_entidad` | Objeto afectado (archivo, id de benchmarking) |
| `detalles` | Contexto en texto libre |
| `fecha` | UTC, `AAAA-MM-DDTHH:MM:SS+00:00`; la genera `auditoria_db` |
| `id_sesion` | Sesión de la aplicación, opcional |

`log_audit` es el único camino de escritura. Si falla, el flujo continúa y el evento completo queda en stderr, con el error (logger `auditoria`).

La tabla solo admite altas: unos triggers impiden `UPDATE` y `DELETE` en ambos backends, y `TRUNCATE` en Supabase. Protege de errores de la aplicación; quien administra la base puede quitarlos.

### Quién emite cada acción

| Emisor | Acciones |
| --- | --- |
| `00_Logueo` | `LOGIN_*` |
| `services/usuarios` | `CONTRASENA_CAMBIADA`, `CONTRASENA_ACTUAL_INCORRECTA`, `ERROR_CAMBIAR_CONTRASENA`; de la gestión: `USUARIO_CREADO`, `USUARIO_ACTIVADO`, `USUARIO_DESACTIVADO`, `ROL_CAMBIADO`, `CONTRASENA_RESTABLECIDA`, `GESTION_USUARIOS_DENEGADA`, `ERROR_GESTION_USUARIOS` |
| `01_Cargar_Datos`, `cargador` | `CARGA_*`, `VALIDACION_*`, `GUARDAR_DATASET`, `ELIMINAR_DATASET` |
| `02_Validar_Datos`, `validador`, `transformador`, `limpiador`, `formateador` (las fechas las lee `datos/fechas`, que no audita) | validación, corrección de tipos, fechas y duplicados |
| `03_Analizar_Calidad`, `analizador` | `EDA_*`, `ERROR_*` |
| `04_Configurar_Datos`, `configurador` | selección del problema y las variables, `*_CONFIGURACION` |
| `services/entrenamiento` (como `Entrenar_Modelos`), `entrenador`, `preprocesamiento`, `modelo_serializer` | `*_BENCHMARKING`, `*_ENTRENAMIENTO*`, preprocesamiento, `*SERIALIZ*` |
| `services/evaluacion` (como `Evaluar_Modelos`), `evaluador`, `graficos_clasificacion`, `graficos_regresion` | `CARGAR_BENCHMARKING`, `EVALUAR_MODELO` (una vez por modelo), `ERROR_*`, `WARNING_*` |
| `07_Validacion_Cruzada`, `validacion_cruzada`, `diagnostico_modelo`, `src/ui/validacion_cruzada` | validación cruzada y diagnóstico |
| `services/recomendacion` (como `Recomendar_Modelo`) | `RECOMENDACION_MODELO`, `SELECCION_MODELO*`, sus errores |
| `recomendador` | `ERROR_RECOMENDAR_MODELO`; hasta PEN-30, también `GENERAR_RECOMENDACIONES` |
| `09_Explicar_Modelo`, `explicador` | explicación SHAP |
| `services/prediccion` (como `Predecir`) | `PREDECIR_DATOS_NUEVOS`, `ERROR_PREDICCION`; no copian valores del archivo |
| `10_Reporte`, `reportes/pdf` | `GENERAR_REPORTE`, `ERROR_REPORTE`, `ERROR_GUARDAR_REPORTE`, `ERROR_GRAFICO_REPORTE` |

Excepciones en `entidad`: el login exitoso guarda `USUARIO`, y `04_Configurar_Datos` usa `entrenar_modelos` al navegar. Desde #11 algunos módulos conservan el nombre de `entidad` de su archivo de origen: `preprocesamiento` usa `entrenador`, los gráficos `visualizador` y `reportes/pdf` `generador`.

### Fechas anteriores a #2 y #12

En SQLite las filas viejas (de `auditoria` antes de #2, del resto antes de #12) tienen la hora local sin zona (`AAAA-MM-DD HH:MM:SS`) y no se modifican. Las nuevas se distinguen por el `+00:00`. Las de entrenamientos anteriores a PEN-32 tampoco tienen zona y se muestran como están.

### Filas anteriores a #1

Antes de #1, 42 llamadas guardaban los campos cruzados. Esas filas no se modifican. Se reconocen y se leen así:

```sql
-- SQLite; en PostgreSQL usar strpos en lugar de instr
SELECT usuario AS id_sesion, accion AS usuario, entidad AS accion,
       id_entidad AS entidad, detalles, fecha
FROM auditoria
WHERE id_sesion IS NULL AND entidad = upper(entidad) AND instr(entidad, '_') > 0;
```

## Límites conocidos

Aceptados a propósito; el porqué está en [DECISIONES.md](DECISIONES.md).

- El login no limita los intentos fallidos: la app publicada es privada.
- Supabase corta cada consulta a los 8 s. Un entrenamiento que no se puede guardar sigue en la sesión, con un aviso, pero no se recupera al volver a entrar.
- El plan gratuito de Supabase pausa el proyecto tras unos 7 días sin uso.
- El rol solo decide quién gestiona usuarios; no hay otros permisos.
- Desactivar una cuenta impide volver a entrar, pero no corta la sesión abierta.
- No hay recuperación de contraseña por correo: la restablece un administrador. Las cuentas no se borran.
- La sesión no sobrevive a recargar el navegador.
- Las predicciones no se guardan: hay que descargarlas.
- Solo se prueba con Python 3.13.

## Reglas para código nuevo

- No devolver `None` ni datos vacíos para indicar un error: lanzar `ErrorDeOperacion` (`src/errores.py`) con un mensaje que la página pueda mostrar. Vacío significa «no hay datos».
- Un `except` que no relanza ni informa solo vale en dos casos, con comentario: fallo esperado, con tipo específico y una alternativa válida; o tarea secundaria que no debe cortar el trabajo, y entonces deja rastro.
- Sin `st.cache_data` en funciones que auditan o leen la sesión.
- Estimadores de scikit-learn: copias nuevas en cada entrenamiento. Fechas en UTC: se toman con `ahora_utc` y se muestran con `legible` (`src/config/fechas.py`).
- Ninguna función de `pages/` con complejidad mayor que 15; ningún módulo con más de 600 líneas.
- Una dependencia nueva requiere una entrada en [DECISIONES.md](DECISIONES.md).
