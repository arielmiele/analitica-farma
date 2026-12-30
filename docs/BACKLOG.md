# Backlog

Trabajo posterior a la versión 1.0.0. Los backlogs anteriores están en [historico/](historico/).

| # | Tarea | Depende de | Decisión | Estado |
|---|---|---|---|---|
| PEN-21 | Reducir `.gitignore` a las reglas que el proyecto usa | — | no | Terminado |
| PEN-22 | Anotar qué clave de Supabase usa el despliegue | — | no | Terminado |
| PEN-23 | Mejorar el criterio para elegir el mejor modelo | — | sí | Terminado |
| PEN-24 | Test de reproducibilidad del entrenamiento | PEN-23 | no | Terminado |
| PEN-25 | Ficha de reproducibilidad en el PDF | PEN-24 | sí | Terminado |
| PEN-26 | Predecir con datos nuevos usando el modelo elegido | PEN-23 | sí | Terminado |
| PEN-27 | Corregir los errores del recorrido de la interfaz | — | sí | Terminado |
| PEN-28 | Barra lateral sin scroll, con más aire en ventanas altas | — | no | Terminado |
| PEN-29 | Tema propio y gráficos, probados también en monitor grande | PEN-28 | sí | Terminado |
| PEN-30 | Simplificar Entrenar, Evaluar y Validación cruzada | PEN-27, PEN-29 | sí | Terminado |
| PEN-31 | Textos y detalles de las demás páginas | PEN-29 | no | Terminado |
| PEN-32 | Corregir tres hallazgos: fechas al entrenar, nombre del dataset guardado y hora en UTC | — | sí | Terminado |
| PEN-33 | Recomendar: presentar la elección del modelo como una sola decisión | — | sí | Terminado |

PEN-25 y PEN-26 son funcionalidades nuevas, pedidas como excepción a «no agregar funcionalidades».

## PEN-23 — Criterio del mejor modelo

En clasificación, el «mejor modelo» del entrenamiento y el criterio inicial de Recomendar usan accuracy, que engaña con clases desbalanceadas. La validación cruzada usa F1 macro (u otra elegida), pero el F1 que ofrece Recomendar es ponderado. Además, se elige mirando el conjunto de prueba, así que la métrica informada del ganador es optimista.

Decidir: con qué métrica y sobre qué datos se ordena (prueba o validación cruzada del entrenamiento). Reemplazaría lo dicho en #14 sobre el ranking.

## PEN-24 — Test de reproducibilidad

Entrenar dos veces con los mismos datos sintéticos y la misma configuración, y exigir las mismas métricas y el mismo orden. Si no se cumple, es un hallazgo a corregir.

## PEN-25 — Ficha de reproducibilidad

Sumar al reporte la huella de los datos, la semilla, las versiones de librerías y los parámetros del modelo elegido, con el alcance: mismos datos, configuración y versiones.

## PEN-26 — Predecir con datos nuevos

Subir un CSV, aplicar el modelo elegido, descargar las predicciones y auditar la acción.

Decidir: qué hacer con columnas faltantes, categorías no vistas y valores fuera del rango de entrenamiento, y si las predicciones se guardan.

## PEN-27 — Errores del recorrido

- Evaluar informa heterocedasticidad casi siempre: ordena los residuos por su propio valor antes de comparar varianzas.
- Un identificador de texto (por ejemplo, el lote) queda preseleccionado como predictora: la detección solo mira fechas.
- Validación cruzada muestra dos puntajes distintos para el mismo modelo sin decir que usan particiones distintas.
- Texto técnico a la vista (`np.int64(8)` al cargar) y plurales como «1 problemas».

## PEN-28 — Barra lateral

Hoy mide 1135 px y no entra en una ventana de 657 px. Compactarla sin quitar datos (menos separación, títulos de sección chicos, cuenta y salida en un desplegable) y dar más aire en ventanas altas con una regla CSS por alto.

## PEN-29 — Tema y gráficos

Tema propio en `config.toml` y gráficos acordes (hoy con fondo blanco sobre tema oscuro y colores puros). Probar en resolución de monitor grande y limitar el ancho del contenido si hace falta.

## PEN-30 — Páginas largas

- Entrenar: no repetir los datos del dataset, juntar los desplegables y ordenar los resultados en pestañas.
- Evaluar: quitar el gráfico que mezcla R² con MSE y la lista de requisitos.
- Validación cruzada: no repetir el gap, nombres legibles, recomendaciones más concretas y pestañas.

## PEN-31 — Textos y detalles

- Login: un solo título, texto más corto, sin línea arcoíris, con logo.
- Bienvenida: estado de la sesión (dataset, modelo y paso pendiente).
- Cargar: pestañas en lugar del desplegable de origen; sin la numeración 1-2-3.
- Validar: resumen arriba, una sola tabla de duplicados, introducción corta.
- Analizar, Configurar y Recomendar: no repetir títulos ni datos.
- Explicar: plegar la información del dataset y traducir `feature` e `importance`.
- Reporte: sin ID largo, agradecimiento ni segundo «Cerrar sesión»; listar lo que incluye el PDF.
- Predecir: acortar la lista de categorías permitidas.

## PEN-32 — Hallazgos corregidos

- En Entrenar, «Mantener como están» convertía las fechas igual que «Convertir automáticamente».
- Al abrir un dataset guardado, el nombre quedaba con el ID recortado.
- La fecha del entrenamiento y la del reporte usaban la hora local.

Decidir: qué hacer con la opción de fechas y cómo mostrar la hora.

## PEN-33 — Decisión del modelo en Recomendar

Dos botones sueltos no dejaban ver que hay que decidir entre el recomendado y otro, y el desplegable de «otro modelo» proponía el recomendado.

Decidir: si el motivo para usar otro modelo es obligatorio.
