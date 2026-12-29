# Backlog

Trabajo posterior a la versión 1.0.0. Los backlogs anteriores están en [historico/](historico/).

| # | Tarea | Depende de | Decisión | Estado |
|---|---|---|---|---|
| PEN-21 | Reducir `.gitignore` a las reglas que el proyecto usa | — | no | Terminado |
| PEN-22 | Anotar qué clave de Supabase usa el despliegue | — | no | Terminado |
| PEN-23 | Mejorar el criterio para elegir el mejor modelo | — | sí | Terminado |
| PEN-24 | Test de reproducibilidad del entrenamiento | PEN-23 | no | Pendiente |
| PEN-25 | Ficha de reproducibilidad en el PDF | PEN-24 | no | Pendiente |
| PEN-26 | Predecir con datos nuevos usando el modelo elegido | PEN-23 | sí | Pendiente |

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
