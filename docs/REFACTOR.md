# Refactor

Cuenta qué se refactoriza, por qué y qué cambió. Los criterios de aceptación de cada tarea están en `BACKLOG.md` y en el issue correspondiente.

## Cómo explicarlo

1. Una auditoría de arquitectura encontró problemas de trazabilidad, pruebas, acoplamiento, dependencias y rigor de ML.
2. Se validó contra el código: 12 correcciones y un hallazgo adicional. Por ejemplo, la "duplicación" de `transformador.py` y `formateador.py` resultó ser funcionalidad paralela (similitud textual de 0,16 y 0,28), y los "dos caminos de autenticación" eran uno vivo y uno muerto.
3. Se convirtió en 14 issues, ordenados para tener tests primero y lo más grande al final.
4. Cada refactor se registra abajo con su resultado medible.

Punto de partida: commit `63c4aca`, el estado auditado (6 de diciembre de 2026).

## Línea base

| Métrica | Antes | Objetivo |
|---|---|---|
| Archivos `.py` / líneas | 56 / 13.811 | Menos líneas por la eliminación de código muerto |
| Líneas en páginas | 3.985 (29%) | Ninguna función de `pages/` con complejidad > 15 |
| Complejidad ciclomática | Promedio 5,9; 30 bloques en C o peor, 3 en F | Sin bloques en F |
| Tests / CI | 0 / ninguno | Al menos 20 tests y CI en verde |
| Funciones sin referencias | 28 (1.588 líneas) | 0, salvo excepciones justificadas |
| Paquetes en `requirements.txt` | 155 (24 sin importar) | Cada uno de los 15 sin explicación, quitado o justificado |
| Llamadas de auditoría con argumentos desordenados | 42 de 78 posicionales | 0, y la firma no admite el uso posicional ambiguo |
| Bloques que tragan excepciones | 14 | 0, o cada uno justificado |
| Accesos directos a `st.session_state` en páginas | 210 | 20 o menos |
| Puntos de despacho de backend | 22 | 1 |
| Módulos con más de 600 líneas | 5 | 0 |

## Plan, en orden de ejecución

Esfuerzo en días de trabajo enfocado. Total: 24 a 39.

| Orden | Issue | Refactor | Depende de | Días | Estado |
|---|---|---|---|---|---|
| 1 | #4 | pytest, ruff y CI | — | 1,5–2 | Pendiente |
| 2 | #1 | Orden de argumentos de `log_audit` | #4 | 0,5–1 | Pendiente |
| 3 | #7 | Secretos y sesión | #4 | 0,5–1 | Pendiente |
| 4 | #5 | Dependencias y datos fuera del repo | #4 | 1–1,5 | Pendiente |
| 5 | #6 | Código muerto y funciones paralelas | #4, #5 | 1–2 | Pendiente |
| 6 | #2 | Auditoría confiable | #1, #4 | 1,5–2,5 | Pendiente |
| 7 | #3 | Errores explícitos | #4 (tras #2) | 1,5–2,5 | Pendiente |
| 8 | #8 | Configuración central y negocio sin Streamlit | #4, #6 | 1–2 | Pendiente |
| 9 | #14 | ML correcto | #4 | 2–3,5 | Pendiente |
| 10 | #9 | Estado de sesión único | #4, #6 | 1,5–2,5 | Pendiente |
| 11 | #12 | Un solo punto de decisión de backend | #2, #8 | 3–5 | Pendiente |
| 12 | #13 | Integridad de modelos guardados | #3, #12 | 2–3 | Pendiente |
| 13 | #11 | Partir módulos grandes | #6 (tras #12) | 2,5–4 | Pendiente |
| 14 | #10 | Servicios y páginas delgadas | #3, #8, #9, #14 | 4–6 | Pendiente |

## Registro de refactores terminados

Al cerrar un issue se agrega una entrada, la más reciente arriba, y se actualiza su estado en la tabla.

```
### AAAA-MM-DD · #N · Título
- Qué cambió: …
- Por qué: …
- Resultado medible: métrica antes → después
- Riesgo y verificación: qué se probó y cómo
- Rompe: … (solo si altera resultados guardados o funciones públicas)
```

Aún no hay refactores terminados.

## Verificación manual después de cada refactor

Con un CSV sintético, nunca con datos reales. Obligatoria tras #8, #9, #10, #11, #12, #13 y #14.

1. Iniciar sesión.
2. Cargar el CSV, validarlo y analizar su calidad.
3. Configurar variable objetivo y predictoras.
4. Entrenar el benchmarking; volver a renderizar la página no debe reentrenar.
5. Evaluar un modelo, correr la validación cruzada, pedir la recomendación y explicar el modelo.
6. Generar el reporte PDF.
7. Consultar la tabla `auditoria`: hay filas de cada paso con `usuario`, `accion`, `entidad` e `id_entidad` en su columna.
8. Cerrar sesión. Ningún paso muestra errores ni excepciones en la consola.