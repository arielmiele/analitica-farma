# Decisiones

Un solo archivo, la más reciente arriba. Cada entrada: contexto, decisión, alternativas descartadas y consecuencias. Se escribe al resolver un issue con etiqueta `decisión` o al elegir algo costoso de reconstruir. Sirve para poder explicar, más adelante, por qué el proyecto quedó como quedó.

## Tomadas

### Elegir el modelo en Recomendar (PEN-33)
- **Contexto:** «Usar este modelo» y «Usar el modelo alternativo» eran dos botones sueltos, y el desplegable proponía el recomendado, que así quedaba registrado como «elección del usuario».
- **Decisión:** un bloque «Decisión: qué modelo usar» con dos opciones y un solo botón que nombra el modelo. El recomendado no figura entre los otros. Para usar otro, el motivo es obligatorio.
- **Descartado:** dos recuadros con un botón cada uno; motivo opcional, que deja sin justificar el apartarse de la recomendación.
- **Consecuencias:** las acciones de auditoría no cambian. Cuando no hay puntajes para recomendar, se elige a mano y el comentario sigue siendo opcional.

### Fechas al entrenar y hora de las pantallas (PEN-32)
- **Contexto:** «Mantener como están» no mantenía las fechas: se convertían igual que con «Convertir automáticamente». La fecha del entrenamiento y la del reporte usaban la hora del servidor sin zona, que en Community Cloud ya es UTC y en una PC no.
- **Decisión:** quitar la opción; quedan «Convertir» y «Eliminar». Las fechas se guardan en UTC y se muestran como `dd/mm/aaaa HH:MM UTC` (`src/config/fechas.py`).
- **Descartado:** renombrar la opción o hacer que los modelos reciban la fecha sin convertir (no la admiten); mostrar la hora del navegador, que no coincidiría con la de `auditoria`.
- **Consecuencias:** las fechas locales ya guardadas se muestran como están, porque no dicen su zona. El nombre del PDF pasa a usar la hora UTC.

### Interpretaciones cortas en Evaluar y logo del login (PEN-31)
- **Contexto:** la interpretación de la matriz de confusión era más alta que el gráfico y repetía cifras; el backlog pedía el login «con logo» y no había ninguno.
- **Decisión:** matriz, ROC y residuos se explican en 2 a 4 frases con números propios y algo que se pueda hacer en la app; las cifras por clase van en una tabla. El logo es un SVG propio (`src/ui/imagenes/logo.svg`) de un solo color, legible en los dos temas, y solo se usa en el login.
- **Descartado:** guardar el texto largo en un desplegable o dejarlo como estaba; usar un icono de Material en lugar del logo; ponerlo también en la barra lateral, que entra justa en una notebook.
- **Consecuencias:** ya no se aconsejan transformaciones de la variable objetivo ni regresión ponderada, que la app no ofrece.

### Páginas largas: qué se muestra y cómo se diagnostica el ajuste (PEN-30)
- **Contexto:** Validación cruzada medía 4900 px y se contradecía: el mismo modelo salía con «Posible overfitting» y «Excelente generalización». Alcanzaba con que la brecha máxima de la curva superara 0,15, y la máxima casi siempre es la de entrenar con pocas filas: en una prueba con datos sintéticos marcó 25 de 26 modelos, 9 solo por eso. Los consejos eran listas fijas, con técnicas que estos modelos no tienen (dropout, épocas).
- **Decisión:**
  - Un solo veredicto (`src/modelos/diagnostico_ajuste.py`), según la brecha con todas las filas: más de 0,10 es sobreajuste moderado y más de 0,15, alto. Si la brecha es aceptable y el puntaje bajo, subajuste. Con las dos cosas manda la brecha.
  - De uno a cuatro consejos con los números del análisis y algo que se pueda hacer en la app: comparar un modelo parecido, quitar predictoras, cargar más filas o revisar los datos.
  - La teoría, en un solo «Acerca de esta página»; sin la «Checklist de Compliance», que mostraba como cumplido lo que la app no comprueba.
  - En Evaluar se quita el gráfico de métricas, también en clasificación: repetía los números de arriba.
- **Descartado:** mantener el criterio y unificar solo los textos; una lista fija corregida; una pestaña «Teoría»; quitar el gráfico solo en regresión.
- **Consecuencias:** en la misma prueba quedan marcados 16 de 26. Los umbrales son orientativos y la página lo dice; están en un solo lugar y el gráfico usa el mismo. Si una partición no se puede calcular, el análisis lo informa en lugar de diagnosticar. Cada análisis deja una fila de recomendaciones en `auditoria`, no dos.

### Tema propio, ancho máximo y gráficos en Plotly (PEN-29)
- **Contexto:** el acento de fábrica es rojo y se confunde con un error. En una ventana de 2560 px el contenido medía 2230 px. Los gráficos de matplotlib eran imágenes con fondo blanco, también en el tema oscuro, y su estilo era global: dependía de qué páginas se habían visitado.
- **Decisión:**
  - Acento azul petróleo y colores definidos por separado en `[theme.light]` y `[theme.dark]`.
  - Una sola paleta de seis colores, elegida con un validador: se distinguen con daltonismo y contrastan 3:1 o más con los dos fondos. Está en `config.toml` y en `estilo_graficos.SERIES`; un test comprueba que coincidan.
  - Contenido de hasta 1280 px, centrado, con un `st.container` en `app.py`.
  - Gráficos en Plotly. El resumen de SHAP sigue como imagen, porque lo dibuja la librería, con el fondo del tema.
  - Los siete botones «Descargar gráfico» se reemplazan por la cámara del gráfico, que genera el PNG en el navegador.
  - En Analizar, un boxplot sobre el histograma reemplaza la «densidad», que cruzaba la variable con el número de fila; se quita la torta y las barras muestran las 20 categorías más frecuentes.
- **Descartado:** repintar las figuras de matplotlib (no cambian de tema hasta el siguiente redibujo); contenido a la izquierda o de 1600 px; `kaleido` para generar el PNG en el servidor (dependencia nueva que necesita Chrome); acento azul o verde (se confunden con los avisos).
- **Consecuencias:** se quita `seaborn`; `matplotlib` queda para el PDF y SHAP. Si se cambia de tema con la página abierta, el resumen de SHAP y la escala de la matriz de confusión se actualizan en la siguiente interacción. En el tema oscuro, el texto de la pestaña activa contrasta 4:1 y no 4,5:1: con un tono más claro no se leería el texto blanco de los botones.

### Barra lateral sin scroll (PEN-28)
- **Contexto:** el menú medía 1135 px y no entraba en una ventana de 657 px.
- **Decisión:**
  - Menos separación, títulos de sección chicos y la cuenta en un `st.menu_button`; en ventanas de 860 px de alto o más, una regla CSS separa los elementos.
  - Barra de 320 px, para que «11. Predecir con datos nuevos (opcional)» se lea entero.
  - Menos margen inferior en `[theme.light.sidebar]` y `[theme.dark.sidebar]`.
- **Descartado:** «· opc.» o quitar «(opcional)» para mantener los 300 px; `st.popover` con enlaces (queda abierto al cambiar de página y tapa el menú); el margen en `[theme.sidebar]` (deja la app fija en el tema claro).
- **Consecuencias:** un color o margen nuevo en la barra se repite en los dos temas (importa para PEN-29). Sumar un paso al menú exige volver a medirlo a 657 px de alto.

### Heterocedasticidad, identificadores de texto y puntajes de validación cruzada (PEN-27)
- **Contexto:** Evaluar agrupaba los residuos ordenados por su propio valor y avisaba heterocedasticidad casi siempre (200 de 200 casos con varianza constante). Un texto distinto en cada fila, como el lote, quedaba preseleccionado como predictora. Validación cruzada muestra un puntaje distinto del entrenamiento sin decir por qué.
- **Decisión:**
  - Test de Levene (p < 0,05) sobre cinco grupos ordenados por el valor predicho; con menos de 10 filas no se evalúa.
  - Un texto con 95 % o más de valores distintos, sin contar filas repetidas, no se preselecciona; se puede agregar a mano. Solo se evalúa con 20 valores o más.
  - La página explica que sus particiones son otras y que el ranking usa el puntaje del entrenamiento.
- **Descartado:** corregir solo el orden y mantener el cociente de varianzas (24 % de falsos positivos con 80 filas, 63 % con 40; Levene, 4 % y 3 % en la misma simulación); exigir 100 % de valores distintos (un lote repetido lo deja pasar); marcar también los enteros sin repetir (puede ser una medición); usar en la página las particiones del entrenamiento (coinciden solo con 5 folds y sin mezclar depende del orden del archivo).
- **Consecuencias:** una columna de texto libre tampoco se preselecciona. Las configuraciones ya confirmadas no cambian.

### Cómo se predice con datos nuevos (PEN-26)
- **Contexto:** el modelo guardado incluye la imputación y el escalado, pero no la codificación previa, que se deducía de los datos. Aplicada a un CSV nuevo fallaba sin aviso: si solo traía la línea L3, L3 pasaba a ser la categoría de referencia y se predecía como L1 (20 en lugar de 120 en la prueba).
- **Decisión:**
  - Al entrenar se guarda la codificación de cada predictora (tipo, formato de fecha, categorías). El CSV nuevo se lee como texto y se interpreta con ella.
  - Si falta una columna que el modelo usa, el archivo se rechaza. Las que sobran se ignoran con un aviso.
  - Una categoría que no estaba al entrenar, un vacío donde no los había (categorías y sí/no), un texto en una columna numérica o una fecha con otro formato dejan esa fila sin predicción, con el motivo. Si había más de 10 categorías, la nueva va a «OTROS» y se marca.
  - Un número o una fecha sin valor usan la media del entrenamiento, y un valor fuera de rango se predice: las dos filas se marcan.
  - Las predicciones no se guardan: se descargan, y la auditoría registra el SHA-256 del archivo, el modelo, el entrenamiento y las cantidades, sin copiar valores.
  - Un entrenamiento anterior pide volver a entrenar.
  - Las columnas creadas con «Extraer variables» en Validar tienen que venir en el CSV.
  - Es el paso 11, opcional; el camino obligatorio sigue terminando en el reporte.
- **Descartado:** completar columnas faltantes con la media; predecir igual lo que no se puede interpretar, o rechazar todo el archivo; no avisar lo que está fuera de rango; una tabla de predicciones o de resúmenes; reconstruir la codificación de los entrenamientos anteriores con su dataset; repetir solas las extracciones de Validar; ubicarla antes del reporte o fuera de los pasos.
- **Consecuencias:** es una excepción a «no agregar funcionalidades». La codificación está escrita dos veces, al entrenar (`preprocesamiento`) y al predecir (`codificacion`); un test exige que den la misma matriz. Con fechas entre las predictoras, casi todo archivo de otro año queda marcado. Si una columna se convirtió a fecha en Validar no se conoce su formato: se deduce del archivo y, si es dudoso, se avisa.

### Qué lleva la ficha de reproducibilidad y de cuándo sale (PEN-25)
- **Contexto:** el reporte no decía con qué repetir un entrenamiento. Se guardaban la huella de los datos, los parámetros y la versión de scikit-learn, pero no la semilla, las demás versiones ni el tratamiento de las fechas, que cambia el orden de las columnas.
- **Decisión:**
  - La ficha se toma al entrenar y se guarda con el entrenamiento: fecha UTC, semilla, pliegues, fechas y versiones de Python, scikit-learn, numpy, pandas, scipy y joblib.
  - La huella es la que ya existe, la de las predictoras y el objetivo antes de tratar las fechas.
  - Un entrenamiento anterior muestra lo que tenga, «No registrado» en el resto y un aviso de que no se asegura repetirlo.
- **Descartado:** leer semilla y versiones al generar el PDF (pueden no ser las usadas); no mostrar ficha en los anteriores; completarlos con valores actuales; sumar el SHA-256 del CSV (no refleja las correcciones ni existe para los datasets guardados); registrar solo tres librerías o todo `requirements.txt`.
- **Consecuencias:** la huella solo la calcula la app: se comprueba entrenando de nuevo y comparando dos reportes. La lista de librerías se mantiene a mano. No cubre el sistema operativo, el equipo ni la versión de la app.

### Qué significa que un entrenamiento sea reproducible (PEN-24)
- **Contexto:** con la semilla fija, dos entrenamientos iguales daban lo mismo, pero elegir las mismas predictoras en otro orden cambiaba las métricas (en datos sintéticos, el F1 macro de prueba de RandomForest pasó de 0,55 a 0,37). Los árboles sortean y desempatan columnas por posición. La app, en cambio, lo trata como la misma configuración.
- **Decisión:** las predictoras se ordenan por nombre antes de entrenar, el mismo criterio de la huella de los datos. El test exige igualdad exacta. El alcance es: mismo archivo, con las filas en el mismo orden, misma configuración y mismas versiones de las librerías.
- **Descartado:** el orden de las columnas del CSV (moverlas cambiaba el resultado); no corregir y solo anotarlo; comparar con tolerancia, que hay que justificar y puede ocultar un cambio real.
- **Consecuencias:** al repetir un entrenamiento anterior, algunas métricas pueden diferir de las guardadas. Las columnas derivadas de fechas y categorías se siguen agregando al final. Con las filas en otro orden cambian la partición y los resultados.

### Con qué se elige el mejor modelo (PEN-23)
- **Contexto:** se ordenaba por accuracy o R² de prueba. Accuracy engaña con clases desbalanceadas, y elegir con la prueba infla la métrica informada del ganador. Recomendar ofrecía criterios repetidos: recall ponderado siempre es igual a accuracy, y R², RMSE y MSE de prueba dan el mismo orden.
- **Decisión:**
  - Se ordena por validación cruzada con los datos de entrenamiento y la métrica elegida al entrenar (F1 macro por defecto, R² en regresión). La prueba solo informa.
  - Recomendar ofrece F1 macro, balanced accuracy, accuracy y precision macro; en regresión, R², RMSE y MAE. Todos por validación cruzada, y arranca en la métrica del entrenamiento.
  - En la prueba, precision, recall y F1 pasan de promedio ponderado a macro, para poder compararlos con la validación cruzada.
  - Un modelo sin puntaje (falló un pliegue) va al final, con aviso. Si ninguno tiene, no hay mejor modelo y se elige a mano.
  - Los empates siguen el orden del catálogo, que es fijo.
  - Los entrenamientos anteriores conservan su orden y su ganador, con un rótulo.
- **Descartado:** seguir con la prueba; F1 macro fijo o accuracy; criterios sobre la prueba o quitar el selector; sumar F1 macro sin sacar las ponderadas; reordenar o no recuperar los entrenamientos anteriores; promediar solo los pliegues que funcionaron; desempatar por desviación o por tiempo (cambia en cada corrida).
- **Consecuencias:** reemplaza lo dicho en #14 sobre el ranking. No elige mejores modelos, informa mejor: en 30 casos sintéticos desbalanceados, el F1 macro real del elegido fue 0,752 con F1 macro de prueba y 0,749 con validación cruzada, pero la prueba lo exageraba en 0,07 y ahora en 0,01. Otro modelo puede tener mejor métrica de prueba que el ganador. Las métricas macro son más bajas que las ponderadas y no se comparan con ellas. En el historial, las filas anteriores dicen `accuracy` o `r2`; las nuevas, la métrica y «(validación cruzada)».

### Cierre en la versión 1.0.0 (PEN-18)
- **Contexto:** el backlog estaba completo y sin hallazgos, con documentos que hablaban de un trabajo en curso, un README desactualizado y más de 70 ramas ya mergeadas.
- **Decisión:** README corto para quien llega desde GitHub; tag y release v1.0.0; se borran las ramas mergeadas, locales y remotas; los backlogs cerrados van a `docs/historico/`.
- **Descartado:** solo corregir lo falso del README o sumarle capturas; marcar solo el tag o nada; conservar las ramas remotas; dejar los backlogs en `docs/`.
- **Consecuencias:** los nombres de las ramas se pierden, no sus commits. Un trabajo nuevo abre un backlog nuevo.

### Gestión de usuarios (PEN-19 y PEN-20)
- **Contexto:** solo existía el administrador que crea `init_db`, y hay que poder mostrar cómo se dan de alta usuarios.
- **Decisión:** el administrador crea las cuentas; la app genera una contraseña temporal que hay que cambiar al entrar. Mínimo 12 caracteres. El administrador elige y cambia roles (`admin` o `usuario`), y solo gestiona usuarios. Nadie gestiona su propia cuenta, así siempre queda un administrador activo. Las cuentas no se borran, porque la auditoría y los datos apuntan a ellas. Es una excepción a «no agregar funcionalidades», y el rol deja de ser solo informativo.
- **Descartado:** auto-registro con aprobación; que el administrador escriba las contraseñas; cortar la sesión abierta al desactivar (alcanza con que no se pueda volver a entrar).
- **Consecuencias:** columna nueva `usuarios.debe_cambiar_password`. SQLite la agrega sola; en Supabase hay que ejecutar el `ALTER TABLE` de `schema_supabase.sql` antes de publicar. No hay recuperación por correo.

### Los textos no dicen dónde se guarda (PEN-17)
- **Contexto:** «Cargar datos» y el login decían «localmente» o «local» también con Supabase, en pantalla y en la auditoría.
- **Decisión:** textos neutros («Guardar dataset», «Datasets guardados»), iguales en los dos backends.
- **Descartado:** nombrar el lugar según el backend («en este equipo», «en la nube»): una condición más que mantener y probar.
- **Consecuencias:** la pantalla no indica dónde quedan los datos. Las acciones `CARGA_LOCAL` y `ERROR_CARGA_LOCAL` conservan su nombre, para no partir el historial.

### Guardar menos y no perder un entrenamiento que no se pudo guardar (PEN-15)
- **Contexto:** Supabase corta cada consulta a los 8 s. Un entrenamiento de 5,4 MB ocupó 2,3 s del servidor (los 5,5 s vistos antes incluían enviarlo y recibirlo de vuelta), así que el límite estaría cerca de 19 MB; es una estimación con un solo caso. Lo que más pesa es RandomForest en regresión (13,8 de 15,8 MB con 5000 × 10) y el mejor modelo se guardaba dos veces. Si el guardado fallaba, se perdía el entrenamiento.
- **Decisión:** el mejor modelo se guarda una sola vez, Supabase devuelve solo el id y el reporte guarda el id de su entrenamiento en lugar de copiar datos y modelos. Si aun así falla, los resultados siguen en la sesión con un aviso. Explicar usa el entrenamiento de la sesión y no el último de la base, que podía ser otro.
- **Descartado:** subir el límite en el servidor (el plan gratuito tiene 500 MB en total y pasado el nuevo límite se perdía igual); solo avisar del tamaño (no evita el fallo); comprimir los datos de entrenamiento (pesan poco frente a los modelos).
- **Consecuencias:** un entrenamiento sin guardar no se recupera al volver a entrar, y su reporte y su elección quedan sin id. Los guardados antes se cargan igual. Las filas anteriores de `reportes` e `historial_ejecuciones` no se corrigen.

### Lo que se edita en Configurar no vale hasta confirmarlo (PEN-14)
- **Contexto:** la página escribía el tipo, el objetivo y las predictoras en la sesión mientras se elegían. Al salir sin confirmar, Entrenar usaba lo editado, incluso un tipo «Sin definir», y si el entrenamiento terminaba quedaba como vigente sin el diálogo de descarte ni su auditoría.
- **Decisión:** un borrador aparte. La configuración vigente solo cambia al confirmar; el borrador se conserva al salir de la página, con un aviso de que falta confirmarlo y «Descartar cambios» para volver al resumen.
- **Descartado:** borrar el borrador al salir (hay que detectar la salida desde `app.py`) y bloquear Entrenar mientras difiera (frena aunque solo se haya ido a mirar).
- **Consecuencias:** fuera de Configurar se lee siempre lo confirmado. Una configuración que no pasa la validación ya no queda escrita en la sesión. Volver a Configurar puede mostrar una edición a medias en lugar del resumen.

### Confirmaciones que sobreviven al redibujo (PEN-13)
- **Contexto:** `app.py` redibuja la página cuando cambia el menú y borraba los mensajes de éxito recién mostrados. Con un entrenamiento recuperado, Recomendar mostraba el mejor modelo mientras el menú nombraba el elegido.
- **Decisión:** el estado recuerda los avisos mostrados en el dibujo y `app.py` los repone antes de su `st.rerun()`. Recomendar agrega arriba una línea «Modelo elegido», siempre que haya uno; el resto de la página no cambia.
- **Descartado:** reemplazar la ficha del mejor modelo por la del elegido (para volver al mejor habría que pedir una recomendación); que cada acción haga su propio `st.rerun()`, que no cubre Validar, donde el menú cambia al repetirse la validación.
- **Consecuencias:** un mensaje que tenga que verse va con `estado.guardar_aviso` y `mostrar_avisos`, no con `st.success`.

### Dónde corre la app y cómo se protege (PEN-11)
- **Contexto:** la app corre en la máquina del desarrollador y en Streamlit Community Cloud, donde quedaba una versión anterior. El disco de Community Cloud no es permanente, el login no limita los intentos y el devcontainer, sin uso, desactivaba CORS y XSRF.
- **Decisión:**
  - Python 3.13 en los dos lados; CI y `ruff` usan solo esa versión. Se borra `.devcontainer/`.
  - En la nube, Supabase con la clave secreta (`sb_secret_...`); en local sigue SQLite.
  - La app publicada es privada: solo entran las personas invitadas, antes de llegar al login.
  - `schema_supabase.sql` activa RLS en todas las tablas y un test lo exige.
  - El Parquet local se conserva y el historial no se purga: su contenido es idéntico al que produce el generador de datos sintéticos.
- **Descartado:** SQLite en la nube (usuarios, auditoría y modelos se pueden perder en un reinicio); limitar los intentos en el código (funcionalidad nueva, y permitiría bloquear a otro usuario a propósito); un proyecto de Supabase aparte para probar (no prueba el que se publica).
- **Consecuencias:** Community Cloud admite una sola app privada por cuenta. Si se hace pública, los intentos de contraseña quedan sin freno. El plan gratuito de Supabase pausa el proyecto tras unos 7 días sin uso. La prueba dejó filas de auditoría que no se pueden borrar.

### Qué se conserva al cambiar de página y dónde van los iconos (PEN-10)
- **Contexto:** quedaban cuatro detalles de ST-3. Varios selectores se olvidaban al cambiar de página y la interfaz mezclaba emojis con iconos Material.
- **Decisión:** se conservan los selectores de análisis (tratamiento de fechas, orden del ranking, modelo en Evaluar y en Validación cruzada, variables de Calidad y modelos a comparar). Iconos Material en botones, desplegables, pestañas, títulos y menú; en los avisos se quita el emoji repetido. La base se prepara una vez por proceso y cada pestaña del navegador lleva el título de su página.
- **Descartado:** conservar solo lo que cambia un resultado (lo demás se seguía perdiendo); conservar además las casillas «Ver…», el modelo alternativo y su comentario; cambiar solo botones y desplegables; no cambiar los iconos.
- **Consecuencias:** si un valor conservado deja de estar entre las opciones, el selector vuelve a la primera (una selección múltiple queda vacía). Si se borra la base con la app abierta, hay que reiniciarla. Quedan emojis en los textos de ayuda, en los indicadores de color de Validación cruzada y en las recomendaciones del dominio.

### El reporte se rehace cuando aparece la calidad, o a pedido (PEN-9)
- **Contexto:** un reporte generado antes de visitar Analizar calidad quedaba sin esa sección y no se podía rehacer. La página anunciaba además «transformaciones aplicadas», que nadie guarda.
- **Decisión:** al aparecer el resumen de calidad se descarta el reporte, como ya pasaba al cambiar el modelo, el criterio o la explicación. «Volver a generar el reporte» lo rehace a pedido. El texto de la página nombra solo las secciones que el PDF tiene.
- **Descartado:** solo descartar (sin cambios no se podía regenerar); solo el botón (el PDF viejo seguía descargable sin aviso); guardar las transformaciones y sumar la sección (funcionalidad nueva).
- **Consecuencias:** la primera visita a Analizar calidad después de generar quita el PDF y desmarca el paso 10. Cada regeneración deja una fila `GENERAR_REPORTE` y otra en `reportes`.

### Solo se dibuja la pestaña que se ve (PEN-8)
- **Contexto:** Streamlit ejecuta el contenido de todas las pestañas en cada redibujo, y Analizar calidad recalculaba además el resumen para el reporte. Con 303.000 filas cada clic tardaba 4,9 s; en Evaluar, hasta 3,2 s.
- **Decisión:** el resumen de calidad se calcula una vez por dataset y queda en el estado. Las pestañas de Calidad, Evaluar y Explicar usan `on_change="rerun"` y dibujan solo la visible (`src/ui/pestanas.py`). Lo elegido en una pestaña sigue al volver, incluido el análisis comparativo de «vs Objetivo» mientras no cambie la selección. Las vistas de Calidad pasan a `src/ui/calidad.py`, una función por pestaña.
- **Descartado:** `st.cache_data` (esas funciones auditan); dejar las pestañas como estaban, que no mejoraba Evaluar ni Explicar; sumar `st.fragment`, que ahorraba unos 0,2 a 0,3 s más a cambio de otra forma de redibujar que explicar.
- **Consecuencias:** cambiar de pestaña ya no es instantáneo: tarda lo que tarde en dibujarse. Un control nuevo dentro de una pestaña necesita `key` y `persist_state` para no perder su valor. Si el resumen de calidad falla, no se reintenta hasta que cambien los datos.

### Avisos al descartar trabajo en Validar (PEN-7)
- **Contexto:** ST-6 dejó sin aviso las correcciones de Validar y «Cambiar tipo de problema». Al revisarlo, ese botón no descarta nada: lo entrenado se borra al confirmar otra configuración, que ya pregunta. En Validar descartan trabajo las correcciones, la extracción de variables y eliminar duplicados.
- **Decisión:** las tres avisan qué se pierde, solo si hay algo hecho después de validar. Las correcciones siguen en el `st.form` y el diálogo se abre al enviar. «Cambiar tipo de problema» queda sin aviso. Reemplaza, para Validar, lo dicho en ST-6.
- **Descartado:** quitar el formulario (redibuja con cada casilla), un aviso fijo sin diálogo y confirmar dos veces el cambio de tipo.
- **Consecuencias:** `confirmar_accion` sirve para cualquier botón, incluido el de un formulario. La validación se repite sola, así que no cuenta como trabajo perdido.

### Los faltantes se completan dentro de cada modelo (PEN-6)
- **Contexto:** los faltantes se completaban con la media de todo el dataset antes de partirlo, así que la prueba y cada pliegue influían en los datos de entrenamiento. Es la misma fuga que #14 cerró para el escalado.
- **Decisión:** el `Pipeline` guardado es imputación (media), escalado y modelo. Los infinitos cuentan como faltantes y una columna sin ningún valor no entra. Los entrenamientos guardados antes se conservan, sin aviso. En el gráfico SHAP los faltantes salen en gris, con una línea que lo explica.
- **Descartado:** completar tras partir con la media del entrenamiento (la fuga seguía entre pliegues); solo documentarlo; avisar en Evaluar que un entrenamiento es anterior; pintar los faltantes con el color de la media, que no distingue un valor medido de uno completado.
- **Consecuencias:** si hay faltantes, las métricas cambian y no se comparan con las anteriores (en pruebas sintéticas, hasta unos 0,03 y en las dos direcciones). Los modelos anteriores se evalúan y se validan igual, pero con faltantes hay que volver a entrenar para explicarlos. `X_train` y `X_test` se guardan con sus faltantes. Las 10 categorías más frecuentes de cada columna se siguen eligiendo con todo el dataset; no miran el objetivo.

### Una sola lectura de fechas (PEN-4)
- **Contexto:** la validación, la corrección de tipos y el entrenamiento leían fechas cada uno a su manera: fuera de «Convertir a fecha», un día/mes se leía como mes/día o quedaba vacío. La detección miraba 5 valores al azar.
- **Decisión:** todo pasa por `src/datos/fechas.py`. Una columna de texto es de fechas si un mismo formato lee todos sus valores; los números nunca. Las ambiguas se leen como día/mes y Validar datos lo dice. Las conversiones que ninguna pantalla usaba (entero, texto, sí/no y modo «forzar») se borran.
- **Descartado:** mes/día por defecto; preguntar el formato por columna (interfaz y estado nuevos); aceptar columnas con un 80 % legible (dejaba vacíos sin decirlo); corregir las conversiones sin uso.
- **Consecuencias:** un valor mal escrito hace que la columna no sea de fechas (Validar lo avisa si al menos el 80 % se lee). Textos como `2024` o `March 2024` pasan a ser categóricos. Con datos día/mes las variables de fecha cambian y conviene reentrenar.

### Con qué datos se valida y qué se configura (PEN-3)
- **Contexto:** la validación cruzada y las curvas usaban solo los datos de prueba, y ninguno de los cinco controles de la página llegaba al cálculo.
- **Decisión:** se valida con los datos de entrenamiento, que el benchmarking pasa a guardar (`X_train`, `y_train`). Funcionan los folds y los puntos de la curva; se quitan métrica, semilla y procesamiento. La métrica es la del entrenamiento.
- **Descartado:** seguir con la prueba y avisarlo (el defecto quedaba); quitar los cinco controles; hacer funcionar los cinco (`precision`, `recall` y `roc_auc` necesitan variantes en multiclase y no aplican a regresión).
- **Consecuencias:** cada entrenamiento guardado ocupa más, porque guarda todas las filas. Los anteriores se validan con la prueba y la página lo avisa. Los puntajes y las curvas no se comparan con los de antes.

### Curvas ROC y Precision-Recall por clase del modelo (PEN-12)
- **Contexto:** las curvas tomaban las clases del test, no del modelo, y la comparación ROC no existe en multiclase: fallaba con cada modelo y auditaba un aviso en cada redibujo.
- **Decisión:** las clases son las del modelo (`classes_`), cada una contra el resto, y solo se trazan las que tienen casos a favor y en contra en el test; las demás se nombran en pantalla. En multiclase, «Comparar Modelos» avisa que la comparación es solo para binaria.
- **Descartado:** una curva por modelo con el promedio macro uno contra todos: más código y un promedio que explicar, para una vista que las métricas ya cubren.
- **Consecuencias:** en multiclase la pestaña «Comparar Modelos» queda solo con el aviso. El AUC del texto es el promedio de las clases con curva.

### Progreso, avisos y matriz de confusión (ST-6, etapas P, E y F)
- **Contexto:** al aplicar el flujo guiado quedaban tres cosas por resolver: los cálculos largos no mostraban avance, cambiar de dataset o de configuración descartaba trabajo sin avisar, y el texto de la matriz de confusión no tenía sentido con la matriz normalizada.
- **Decisión:**
  - Progreso con una barra (`st.progress`) que el dominio alimenta con un `al_avanzar(hecho, total, texto)` opcional; SHAP calcula por lotes de filas con los mismos valores.
  - Diálogo de confirmación solo si hay trabajo hecho que descartar; la lista sale de las mismas reglas del menú (`flujo.trabajo_hecho_desde`).
  - El texto de la matriz usa siempre conteos, aunque el gráfico esté normalizado, y las clases salen con su nombre original.
- **Descartado:** `st.status` con un registro de lo ya calculado (más elementos y más estado para lo mismo), un botón «Cancelar» (tocar otro control ya corta el cálculo y no hay forma limpia de interrumpirlo), confirmar siempre, y avisar también en las correcciones de Validar y en «Cambiar tipo de problema», que quedan sin aviso.
- **Consecuencias:** la barra no estima el tiempo restante salvo en SHAP, el único con partes parejas. Un entrenamiento o una explicación en curso se corta al tocar otro control, igual que con el spinner anterior.

### Cómo se navega y qué cuenta como hecho (ST-6)
- **Contexto:** al aplicar el flujo guiado de ST-4 hubo que fijar reglas que las maquetas no decían.
- **Decisión:**
  - Tono neutro con infinitivo en todos los textos («Seleccionar una variable»).
  - Configurar queda bloqueado hasta pasar por Validar; con problemas pendientes se puede seguir, con aviso.
  - Opcionales: Analizar calidad, Evaluar, Validación cruzada y Explicar. El reporte exige un modelo elegido.
  - Las reglas de pasos viven en `src/state/flujo.py` y las usan el menú y el encabezado de cada página.
  - Navegación: menú propio con un botón «Continuar» siempre a la vista, y un pie en cada página con «← paso anterior» y «paso siguiente →» con la numeración del menú, más «Omitir lo opcional». Elegido por el desarrollador tras probar una versión con «Siguiente» arriba y que saltaba pasos.
  - Entrenar solo recupera de la base un entrenamiento anterior si coincide con la configuración actual (objetivo, tipo y predictoras); si no, no se muestra ni cuenta como hecho.
- **Descartado:** un único botón sin barra al pie, y dibujar el menú después de la página (tras `st.stop()` Streamlit no deja dibujar: las páginas bloqueadas quedaban sin menú; el menú va antes y `app.py` lo redibuja si la página cambió algo de lo que muestra).
- **Consecuencias:** se dejan de auditar `EDA_NO_DATOS` y `NAVEGACION`. El entrenamiento guardado no se compara por contenido del dataset (guarda `id_dataset`, una huella de los datos ya preprocesados; podría usarse más adelante). La sesión no se conserva al recargar el navegador (decisión #7).

### Flujo guiado, sin fusionar páginas (ST-4)
- **Contexto:** en el recorrido no se veía el paso siguiente, el progreso iba atrasado y marcaba pasos sin hacer, y cada página reaccionaba distinto cuando faltaba algo.
- **Decisión:** nivel 2: textos y nombres coherentes, un menú propio que es el progreso, pasos bloqueados hasta tener lo previo y el paso siguiente a la vista, según las maquetas de `BACKLOG_STREAMLIT.md`. Entran en ST-6 el hallazgo 11 de ST-3 y la interpretación de la matriz de confusión.
- **Descartado:** solo retoques (no arregla el menú ni el progreso) y fusionar páginas (rehace páginas, tests y checklist). Quedan sin fecha el hallazgo 14 y las fechas día/mes.
- **Consecuencias:** cambia la navegación y hay que actualizar sus tests y la verificación manual.

### Límite de carga de 200 MB (ST-3)
- **Contexto:** la página de carga anuncia 500 MB, pero Streamlit corta en 200 MB.
- **Decisión:** el límite es 200 MB y el mensaje se corrige en ST-5.
- **Descartado:** subir el límite a 500 MB: la app tiene el dataset entero en memoria.
- **Consecuencias:** `.streamlit/config.toml` pasa a versionarse (ST-5).

### Skills de Streamlit instaladas para el usuario (ST-2)
- **Contexto:** desde la 1.57 las skills vienen en el paquete y `streamlit skills` las instala en el proyecto, con enlaces, o para el usuario.
- **Decisión:** `streamlit skills --global`. Instala una skill que busca en cada proyecto la documentación del Streamlit instalado.
- **Descartado:** enlaces solo en este proyecto: en Windows exigen el Modo de desarrollador y repetir el comando en cada clon.
- **Consecuencias:** el repositorio no cambia ni hay nada que ignorar en Git. Cada máquina la instala por su cuenta, y puede actualizarse sola al arrancar una app con un Streamlit más nuevo.

### Streamlit 1.68.0 y el mismo autenticador (ST-1)
- **Contexto:** la app usaba 1.46.0 y la última era 1.68.0. El principal riesgo era el login: `streamlit-authenticator` 0.3.3 no pone tope de versión, pero nada confirmaba que funcionara con el servidor nuevo (desde 1.57).
- **Decisión:** salto directo a 1.68.0. El autenticador queda en 0.3.3, que pasó los tests y el recorrido en navegador. `use_container_width=True` pasa a `width="stretch"`.
- **Descartado:** dos pasos (1.57 y después la última) o quedarse; subir el autenticador a 0.4.2, que cambia su API y el formato de las credenciales.
- **Consecuencias:** Streamlit ahora trae Starlette y Uvicorn. Requiere Python 3.11 o superior.

### Servicios sin caché y páginas como orquestadoras (#10)
- **Contexto:** el entrenamiento vivía en una función con `st.cache_data` que auditaba y leía la sesión, invalidada con un contador; las páginas 05, 06 y 08 calculaban y auditaban.
- **Decisión:** `src/services/` orquesta y audita. Solo entrena el botón «Iniciar evaluación»; los resultados viven en la sesión y en la base. El cálculo va al dominio y la presentación a `src/ui/`. Al redibujar no se repite la auditoría: cada modelo evaluado se registra una vez y los gráficos ya no registran sus éxitos.
- **Descartado:** caché por firma de datos y configuración; que «Forzar nuevo entrenamiento» entrene; conservar los eventos `*_OK` de cada gráfico.
- **Consecuencias:** reentrenar con lo mismo vuelve a entrenar. Los eventos `*_OK` de gráficos solo existen en filas anteriores. Cada benchmarking queda a nombre de quien entrena; los anteriores, como usuario 1. Sin modelo cargado no se dibujan predicciones.

### Módulos partidos moviendo funciones enteras (#11)
- **Contexto:** `visualizador` y `entrenador` superaban las 600 líneas y `generar_reporte_completo` tenía complejidad 46.
- **Decisión:** se separa por módulo, sin cambiar nombres. Lo que no dibuja (interpretaciones y preprocesamiento) queda aparte y con tests; los gráficos se agrupan por tipo de problema; el reporte se divide en piezas del PDF y secciones. Sin módulos puente.
- **Descartado:** separar dentro de cada gráfico el cálculo de la curva del dibujo (reescribirlos, sin un beneficio para explicar el proyecto).
- **Consecuencias:** los gráficos siguen calculando sus curvas con scikit-learn. La `entidad` de auditoría conserva los nombres anteriores, para no partir el historial.

### Modelos firmados con HMAC y clave fuera de la base (#13)
- **Contexto:** los modelos se guardan con `joblib` en la base y se cargaban sin comprobar nada; `joblib.load` puede ejecutar código.
- **Decisión:** cada modelo lleva un HMAC-SHA256 calculado con `model_key`, un secreto que no está en la base, y sus metadatos (versión de scikit-learn, fecha, parámetros y huella de los datos de entrenamiento como id de dataset). La firma se comprueba antes de `joblib.load`. Los modelos siguen en `resultados_completos`. Los anteriores, sin firma, no se cargan.
- **Descartado:** SHA-256 sin clave (quien escribe en la base podría cambiar modelo y hash); archivos aparte o Storage; firmar una vez lo ya guardado.
- **Consecuencias:** sin `model_key` la app no arranca; si la clave cambia, hay que volver a entrenar. No protege de quien tenga a la vez la base y la clave. Los metadatos no van firmados: son informativos.

### SQLite principal y Supabase probado con un doble (#12)
- **Contexto:** cada módulo de la capa de datos preguntaba qué backend usar y nada vigilaba que los dos siguieran iguales. No hay despliegue activo.
- **Decisión:** SQLite es el backend principal y la referencia; Supabase ofrece las mismas funciones y se revisa antes de desplegar. Solo `backend.elegir` decide. En los tests, Supabase se reemplaza por un doble que compara contra `schema_supabase.sql`. Todas las fechas se guardan en UTC.
- **Descartado:** verificar ambos a mano en cada cambio; probar contra el proyecto real; dejar Supabase sin tests; una clase o un paquete por backend; mantener la hora local.
- **Consecuencias:** un problema propio del servidor (permisos, tipos, RLS) solo aparece al probar con Supabase real. En la base local conviven filas en hora local y en UTC.

### Estado de sesión único (#9)
- **Contexto:** claves por cadena repartidas entre páginas, dos nombres para las predictoras, datos y modelos que sobrevivían al cambiar de dataset o de usuario.
- **Decisión:** las claves de negocio se declaran en `src/state/estado.py` y las predictoras son `variables_predictoras`. Un dataset nuevo o modificado descarta todo lo derivado; cambiar la configuración confirmada descarta los modelos; reentrenar descarta recomendación, explicación y reporte. Cerrar sesión borra todo el estado. La variable objetivo de los gráficos exploratorios (`target_col`) sigue separada de la del modelado.
- **Descartado:** reiniciar solo al cargar otro dataset; dejar el comportamiento anterior; borrar solo las claves de usuario al salir; una sola clave de variable objetivo.
- **Consecuencias:** tras corregir datos hay que volver a configurar y entrenar. Después de descartar resultados, Entrenar Modelos no recupera el último benchmarking de la base.

### Qué se explica en clasificación (#18)
- **Contexto:** SHAP solo explicaba algunos algoritmos, y en clasificación hay un valor por clase.
- **Decisión:** se explica `predict_proba` para todos. En binaria el gráfico de detalle es de la clase menos frecuente; en multiclase el ranking promedia las clases y hay un gráfico por pestaña. Muestra de hasta 500 filas.
- **Descartado:** la segunda etiqueta por orden alfabético; una pestaña por clase en binaria; solo el ranking en multiclase; un explainer distinto por algoritmo.
- **Consecuencias:** las importancias están en unidades de probabilidad. Tarda más en los modelos que antes usaban un explainer propio.

### Métrica de validación cruzada y clases con pocas muestras (#14)
- **Contexto:** la validación cruzada usaba siempre `accuracy`, que da un puntaje alto a un modelo que ignora la clase minoritaria. La partición no se estratificaba.
- **Decisión:** en clasificación el defecto es F1 macro, con balanced accuracy y accuracy como alternativas al entrenar; regresión sigue con R². La validación cruzada usa la métrica con que se entrenó. El ranking sigue por accuracy de test. Si alguna clase no permite estratificar, se parte al azar y se avisa; también se avisa con menos de 5 filas por clase en entrenamiento.
- **Descartado:** balanced accuracy o accuracy por defecto; detener el entrenamiento; excluir las filas de la clase rara.
- **Consecuencias:** el puntaje de validación cruzada de clasificación no se compara con el anterior. Con clases muy raras, sus métricas no son fiables aunque el entrenamiento termine.

### El escalado viaja con el modelo (#14)
- **Contexto:** se escalaba todo el entrenamiento antes de la validación cruzada y el escalador no se guardaba, así que SHAP recibía datos sin escalar.
- **Decisión:** cada modelo es un `Pipeline` de escalado y estimador. Los guardados antes siguen sirviendo para evaluar, pero para explicarlos hay que volver a entrenar.
- **Descartado:** guardar el escalador aparte; explicar los modelos viejos con un aviso.
- **Consecuencias:** `X_test` se guarda sin escalar. Los benchmarkings anteriores no son comparables con los nuevos.

### Dependencias, datos versionados y codificación de CSV (#5)
- **Contexto:** `requirements.txt` fijaba 155 paquetes, casi todos transitivos o sobrantes. Había un dataset en Parquet versionado, y bases SQLite antiguas en el historial. `chardet` no estaba declarado, así que todo CSV se leía como UTF-8.
- **Decisión:** se declaran solo las dependencias directas, con versión fija. El Parquet (datos sintéticos) sale del repositorio y el historial no se purga: no hay datos reales ni credenciales vigentes (la cuenta de Snowflake de un ejemplo antiguo ya no existe). Los CSV se leen como UTF-8 y, si falla, como Latin-1.
- **Descartado:** congelar todos los transitivos; purgar el historial; declarar `chardet`.
- **Consecuencias:** las versiones transitivas pueden variar entre instalaciones. El historial conserva el Parquet y las bases antiguas.

### Sesión, rol y credenciales (#7)
- **Contexto:** el `cookie_key` y la contraseña del administrador inicial estaban en el código. `streamlit-authenticator` 0.3.3 acepta una cookie firmada con esa clave aunque `cookie_expiry_days` sea 0, así que con el valor publicado se podía entrar sin contraseña.
- **Decisión:** ambos secretos se leen de `[auth]` en secrets o de `AUTH_COOKIE_KEY` y `AUTH_ADMIN_PASSWORD`, por `src/state/secretos.py`. `cookie_expiry_days` se mantiene en 0. `rol` es un dato informativo. El login sigue cargando las credenciales de todos los usuarios activos.
- **Descartado:** sesión de 8 horas (cambia el comportamiento y obliga a borrar la cookie al salir); permisos por rol (funcionalidad nueva); reemplazar la librería de login.
- **Consecuencias:** recargar la página pide la contraseña. Cambiar el código no cambia las contraseñas ya guardadas.

### Opciones de corrección de tipos (#16)
- **Contexto:** la página pasaba el texto de la opción como tipo de dato. "Categórica" no estaba soportada y la conversión a fecha devolvía texto, leído primero como mes/día.
- **Decisión:** "categórica" convierte a `category`. "Fecha" devuelve fechas reales, con el primer formato que lea todos los valores (ISO, luego día/mes/año); si ninguno lo hace, error y la columna no cambia.
- **Descartado:** quitar la opción categórica; dejar la interpretación automática de pandas, que deja vacíos sin aviso.
- **Consecuencias:** una fecha ambigua en toda la columna (`05/03/2024`) se lee como día/mes. Un código numérico convertido a categórica deja de tratarse como cantidad.

### Variables categóricas y modelos ya guardados (#15)
- **Contexto:** las columnas one-hot y las booleanas se descartaban antes de entrenar. En la base local, los 6 benchmarkings guardados tenían alguna predictora ausente.
- **Decisión:** ambas llegan al modelo como números. Los benchmarkings guardados se conservan: siguen funcionando como antes, pero no son comparables con los nuevos; para incluir esas variables hay que reentrenar.
- **Descartado:** avisar en pantalla (agrega interfaz) e invalidar o borrar lo guardado.
- **Consecuencias:** las métricas cambian en datasets con categóricas o booleanas.

### Registros de auditoría con campos cruzados (#1)
- **Contexto:** 42 llamadas a `log_audit` guardaban los campos en columnas equivocadas. En la base local eran 538 de 1027 filas; Supabase no se consultó.
- **Decisión:** las filas antiguas no se tocan; `ARQUITECTURA.md` explica cómo reconocerlas y leerlas. La firma pasa a ser solo por nombre. En las llamadas corregidas, `id_entidad` es el objeto afectado si la función lo tiene a mano y `N/A` si no.
- **Descartado:** marcarlas, o corregirlas con un script: ambas alteran un registro de auditoría.
- **Consecuencias:** las consultas sobre el historial deben contemplar las dos formas.

### Ruff, tests y CI (#4)
- **Contexto:** no había lint ni tests, y el código tenía hallazgos previos que no correspondía corregir en este issue.
- **Decisión:** reglas por defecto de ruff (`E4`, `E7`, `E9`, `F`: errores reales), `B` (bugs probables), `S110`/`S112` (excepciones tragadas, las necesita #3) y `C901` con máximo 15 (regla del proyecto). Los hallazgos previos se exceptúan por archivo y regla en `pyproject.toml`. CI en Python 3.11 (devcontainer) y 3.13 (local). `pytest` y `ruff` van en `requirements-dev.txt` para que el despliegue no los instale.
- **Descartado:** solo las reglas por defecto; `# noqa` por línea, que obligaba a modificar muchos archivos fuente.
- **Consecuencias:** un hallazgo nuevo de una regla ya exceptuada en el mismo archivo no se detecta. La lista se achica a medida que se cierran issues.

### Objetivo y alcance
- **Contexto:** el proyecto fue un trabajo final de Licenciatura, ya aprobado. Un único desarrollador.
- **Decisión:** el objetivo es mejorar calidad, mantenibilidad y capacidad de explicación. El backlog no agrega funcionalidades: los refactors conservan el comportamiento, salvo los casos marcados `Rompe` en `docs/REFACTOR.md`.
- **Descartado:** Scrum, ceremonias, documentación corporativa, tablero de proyecto.
- **Consecuencias:** documentación mínima; cada cambio se justifica con una entrada breve, no con un proceso.

### Documentación mínima
- **Decisión:** `README.md`, `CLAUDE.md`, `docs/ARQUITECTURA.md`, `docs/DECISIONES.md` y `docs/REFACTOR.md`. La auditoría y su validación quedan congeladas en `docs/historico/`.
- **Descartado:** `CHANGELOG.md`, `OPERACION.md`, `MODELO-DE-DATOS.md`, ADRs numerados.
- **Consecuencias:** donde `BACKLOG.md` o un issue dice "línea en CHANGELOG", se entiende entrada en `docs/REFACTOR.md`. El contrato de auditoría y el esquema están en `ARQUITECTURA.md`; los hechos verificados de Supabase, en la sección siguiente. La verificación manual está en `REFACTOR.md`.

### Mejoras incrementales, sin cambio de tecnología
- **Contexto:** la auditoría sugería SQLAlchemy Core con Alembic para unificar la capa de datos.
- **Decisión:** se mantienen `sqlite3` y el cliente de Supabase. El issue #12 unifica el punto de decisión del backend dentro de lo existente.
- **Descartado:** reescribir el proyecto, ORM, herramientas de migración.
- **Consecuencias:** el esquema sigue definido en dos archivos y un test lo vigila.

### Alcance: solo lo validado
- **Contexto:** la auditoría tuvo 20 hallazgos. La validación contra el código corrigió 12 imprecisiones y agregó un hallazgo.
- **Decisión:** el backlog cubre los 18 hallazgos de severidad Alta y Media validados, más las conexiones `sqlite3` directas de `evaluador.py`.
- **Descartado:** incluir los 2 hallazgos de severidad Baja sin validarlos.
- **Consecuencias:** nomenclatura, `sys.path` y docstrings desactualizados quedan fuera hasta validarse.

### Orden de ejecución
- **Contexto:** no hay tests y hay un defecto de auditoría que se agrava con el uso.
- **Decisión:** #4 → #1 → #7 → #5 → #6 → #2 → #3 → #8 → #14 → #9 → #12 → #13 → #11 → #10. Tests primero; auditoría pronto; código muerto antes de mover código; lo más grande al final.
- **Descartado:** empezar por las refactorizaciones grandes.
- **Consecuencias:** hay puntos de corte naturales: tras #4, #1, #7 y #5 el proyecto ya es más seguro; tras #6, #2 y #3 también es más confiable. El resto se hace de a un issue.

### Qué no se guarda en GitHub
- **Contexto:** el repositorio es público y su historial queda expuesto.
- **Decisión:** no se versionan secretos, datasets reales, modelos entrenados, `*.db`, notas personales (`docs-private/`), logs ni exportaciones de auditoría. Los tests usan datos sintéticos.
- **Consecuencias:** #5 deja de versionar `data/`.

### Secreto de sesión fuera del código
- **Contexto:** el `cookie_key` está escrito en `pages/00_Logueo.py`.
- **Decisión:** se lee de secrets o de la variable `AUTH_COOKIE_KEY` (#7). El valor anterior se considera comprometido.
- **Descartado:** un valor por defecto en el código.
- **Consecuencias:** sin la variable, la app falla con un mensaje claro.

### La conversión de unidades no se conserva
- **Contexto:** había dos `convertir_unidades` distintas, en `formateador.py` y `transformador.py`, y ninguna pantalla las usaba (#6).
- **Decisión:** se borran las dos.
- **Descartado:** conservar una sin uso, o conectarla a una pantalla (sería una funcionalidad nueva).
- **Consecuencias:** si hace falta, se recupera del historial de Git; `tests/test_codigo_muerto.py` impide dejar funciones sin llamar.

### Fallo de auditoría visible en consola (#2)
- **Contexto:** dos `except: pass` perdían el evento sin rastro.
- **Decisión:** `log_audit` es el único que captura; escribe en stderr el evento perdido y el error, y la aplicación sigue.
- **Descartado:** guardar además un archivo local (en la nube el disco suele borrarse) o cortar la operación.
- **Consecuencias:** el rastro se pierde al cerrar la consola.

### `SQLiteHandler` eliminado (#2)
- **Contexto:** cinco páginas lo creaban y ninguna escribía mensajes, así que nunca se ejecutaba.
- **Decisión:** se borran el handler, `setup_logger` y sus llamadas.
- **Descartado:** conservarlo y usarlo: dos caminos para escribir la misma tabla.
- **Consecuencias:** todo registro pasa por `log_audit`.

### La tabla `auditoria` solo admite altas (#2)
- **Contexto:** con la clave que puede escribir también se podía modificar y borrar.
- **Decisión:** triggers que impiden `UPDATE` y `DELETE` en SQLite y Supabase, y `TRUNCATE` en Supabase.
- **Descartado:** solo documentarlo.
- **Consecuencias:** corregir o depurar filas exige quitar el trigger a propósito. No protege de quien administra la base.

### Cuándo un `except` es deliberado (#3)
- **Contexto:** había `except` que ocultaban fallas reales junto a otros razonables.
- **Decisión:** solo vale ignorar o absorber un error en dos casos, siempre comentados: (a) fallo esperado, con tipo específico y una alternativa válida; (b) tarea secundaria que no debe cortar el trabajo, dejando rastro en la auditoría o el log.
- **Descartado:** dejar el comportamiento y solo comentar cada `pass`.
- **Consecuencias:** ruff (`S110`, `S112`) ya no tiene excepciones por archivo.

### Los fallos se lanzan (#3)
- **Contexto:** `None` o vacío no dicen qué pasó y se pueden ignorar sin querer.
- **Decisión:** las operaciones que fallan lanzan `ErrorDeOperacion`; las páginas lo muestran. Un modelo que no se puede guardar o cargar se anota en ese modelo, sin frenar a los demás.
- **Descartado:** devolver `{success, error}`.
- **Consecuencias:** se incluyeron funciones que el issue no nombraba (analizador, evaluador, carga de datos y de modelos).

### Configuración inyectada al arrancar (#8)
- **Contexto:** la capa de datos importaba Streamlit para leer `st.secrets`.
- **Decisión:** `src/state/secretos.py` es el único que lee `st.secrets`; `app.py` pasa los valores a `src/config/ajustes.py`, que no depende de Streamlit y usa las variables de entorno para lo que no reciba.
- **Descartado:** leer `secrets.toml` directamente: duplica la búsqueda de Streamlit y en la nube los secretos pueden no estar en ese archivo.
- **Consecuencias:** un script que no pase por `app.py` solo ve las variables de entorno.

### El gestor de sesión sigue usando la base de datos (#8)
- **Contexto:** `session_manager.py`, de la capa de interfaz, registra inicio y fin de sesión con `sesiones_db`.
- **Decisión:** se mantiene como excepción anotada hasta que #10 cree `src/services/`.
- **Descartado:** adelantar ese servicio ahora.
- **Consecuencias:** hay un import que no respeta las capas. Resuelto en #10 con `services/sesion`.

### Trazabilidad de la elección y del entrenamiento (PEN-5)
- **Contexto:** recomendar y elegir se auditaba dos veces, la elección solo vivía en la sesión, un entrenamiento guardado se recuperaba con otro CSV de las mismas columnas y los nombres de auditoría no eran uniformes.
- **Decisión:** la elección se guarda en una tabla nueva, `selecciones_modelo` (solo altas; vale la última), y vuelve junto con el entrenamiento anterior. El entrenamiento guarda una huella de los datos sin convertir (`huella_origen`) y solo se recupera si coincide. Los nombres se unifican de acá en adelante: acciones en mayúsculas y `entidad` con el módulo.
- **Descartado:** dejar la elección solo en la auditoría; guardarla como columna de `benchmarking_modelos` (exige migrar la tabla); comparar con `id_dataset`, que se calcula después de tratar las fechas; documentar los nombres sin cambiarlos.
- **Consecuencias:** los entrenamientos guardados antes no tienen huella y no se recuperan. Si los datos se corrigieron en Validar, hay que repetir las correcciones para recuperarlos. Una recomendación que no se confirmó con «Usar este modelo» no se guarda. En Supabase hay que crear `selecciones_modelo` desde `schema_supabase.sql`. El historial de auditoría queda con las dos formas.

## Hechos de Supabase por verificar

No queda ninguno pendiente. Al verificarlos, se anota aquí el resultado.

Verificado el 29/12/2026 (#13): el despliegue en Community Cloud usa la clave secreta (`sb_secret_...`) y funciona; confirmado por el desarrollador.

Verificado el 14/12/2026 (#2): `auditoria` tenía RLS sin políticas ni triggers; `anon` y `authenticated` no acceden, pero `service_role` y `postgres` se saltan RLS y podían modificar y borrar. Ese día se aplicaron los triggers de `schema_supabase.sql` (migración `auditoria_solo_altas`) y se comprobó que un `UPDATE` falla.

## Abiertas

Ninguna.
