# Guion de la defensa · SAD-ERC

**Trabajo de Curso · Inteligencia Artificial y Aprendizaje Automático · Grupo 401**
Dennis A. Rodríguez Larramendi · 15 minutos de exposición + 5 de preguntas

> Regla de oro: cada diapositiva responde una pregunta. Si el tiempo aprieta, se recortan las
> diapositivas 9 y 13 (los números ya están en el informe); nunca se recortan la 11, la 12 ni la 14.

| # | Diapositiva | Tiempo | Acumulado |
|---|---|---|---|
| 1 | Portada | 0:40 | 0:40 |
| 2 | El problema | 1:30 | 2:10 |
| 3 | Tres módulos, un sistema | 1:00 | 3:10 |
| 4 | Datos | 1:00 | 4:10 |
| 5 | Arquitectura | 0:50 | 5:00 |
| 6 | Módulo 1 · Resultados | 1:40 | 6:40 |
| 7 | Módulo 3 · AG | 1:20 | 8:00 |
| 8 | Módulo 3 · Honestidad | 1:00 | 9:00 |
| 9 | Módulo 2 · Difuso | 1:20 | 10:20 |
| 10 | Módulo 2 · Superficie | 0:40 | 11:00 |
| 11 | Integración · Casos | 1:40 | 12:40 |
| 12 | Validación · Escenarios | 0:50 | 13:30 |
| 13 | Limitaciones | 0:40 | 14:10 |
| 14 | Conclusiones | 0:50 | 15:00 |
| 15 | Cierre | — | 15:00 |

---

## 1. Portada (0:40)

> Buenos días. Voy a presentar **SAD-ERC**, un sistema de apoyo a la decisión para el tamizaje de
> enfermedad renal crónica. No es un clasificador con una interfaz: es la integración de tres
> módulos —aprendizaje automático, un algoritmo genético y un sistema difuso— sobre un dataset
> público de 400 pacientes. Todo el código, los datos y las figuras están en el repositorio que
> aparece en pantalla, con semilla fija y pruebas unitarias.

*Consejo:* decir el nombre del sistema y el dominio en la primera frase. No leer el título completo.

## 2. El problema (1:30)

> Empiezo con una cifra incómoda. La regresión logística de este estudio alcanza **96,25 % de
> exactitud** en el conjunto de prueba. Un número excelente. Y sin embargo **deja sin detectar a 3
> de los 50 pacientes con ERC**.
>
> Eso no es un error aritmético: es lo que la exactitud esconde. La exactitud promedia todos los
> errores como si costaran lo mismo. En ERC, un falso negativo es un paciente que vuelve a su casa
> con la enfermedad sin diagnosticar; un falso positivo es una consulta adicional. No son
> equivalentes.
>
> Además, un umbral sobre la probabilidad trata igual 0,51 y 0,95. La pregunta que guía todo el
> trabajo es: **¿qué debería hacer un médico con la salida del modelo?** La respuesta no cabe en
> una etiqueta.

*Énfasis:* "3 de 50" y "¿qué debería hacer un médico?". Son las dos ideas que se retoman en las
conclusiones.

## 3. Tres módulos, un sistema (1:00)

> Para responderla dividí el problema en tres responsabilidades.
>
> **Módulo 1, aprendizaje automático:** preprocesamiento sin fuga de información, tres modelos
> supervisados, validación cruzada repetida y un conjunto de prueba reservado. La métrica
> principal es el F1 de la clase ERC, no la exactitud.
>
> **Módulo 3, búsqueda:** un algoritmo genético implementado desde cero que selecciona variables.
> Lo pongo segundo a propósito: su salida condiciona la entrada del modelo.
>
> **Módulo 2, conocimiento e incertidumbre:** un sistema difuso Mamdani de 18 reglas que combina la
> probabilidad con creatinina y hemoglobina y produce una prioridad, una conducta y alertas.
>
> La integración no es una suma: el AG define las variables, el modelo produce una probabilidad y
> el difuso la convierte en una recomendación explicable.

## 4. Datos (1:00)

> El dataset es el *Chronic Kidney Disease* de la UCI, de Rubini y Eswaran: 400 pacientes, 250 con
> ERC y 150 sin ERC, 24 variables predictoras. Once numéricas, tres ordinales y diez binarias.
>
> La auditoría encontró **1012 celdas faltantes, el 10,1 %**, repartidas en las 24 variables, y
> ningún duplicado. También tres líneas del ARFF con una coma extra, que el lector corrige de forma
> explícita.
>
> La decisión de diseño importante: **no se elimina ningún paciente**. Descartar a quien no se le
> hizo una prueba introduce sesgo de selección. La imputación se hace dentro del pipeline, ajustada
> solo con el pliegue de entrenamiento, y añade un indicador de ausencia.
>
> La figura muestra por qué el problema no es trivial: creatinina y hemoglobina separan, pero hay
> solapamiento en la zona de decisión.

## 5. Arquitectura (0:50)

> Este es el flujo completo. El AG selecciona variables; el modelo recibe solo esas variables y
> devuelve una probabilidad; el motor difuso la combina con creatinina y hemoglobina y produce la
> prioridad, la categoría y la conducta.
>
> Hay dos detalles que quiero señalar. Primero, la creatinina entra al módulo difuso **directamente**,
> sin pasar por el modelo: eso es deliberado y lo explico en la diapositiva 7. Segundo, cuando la
> probabilidad cae entre 0,40 y 0,60 el sistema marca **zona gris** y pide confirmación en lugar de
> decidir.

## 6. Módulo 1 · Resultados (1:40)

> Los tres modelos se evaluaron con el mismo preprocesamiento y validación cruzada estratificada
> de 5 pliegues por 3 repeticiones sobre 320 pacientes; los 80 restantes se tocaron una sola vez.
>
> La regresión logística obtiene 0,9785 de F1 en validación cruzada y 96,91 % en prueba. La SVM con
> núcleo RBF calibrada sube a 0,9903 y 97,96 %. El bosque aleatorio gana en validación cruzada con
> **0,9926 ± 0,0098** y acierta los 80 pacientes de prueba.
>
> Pero quiero ser cuidadoso: **la diferencia entre modelos es menor que la incertidumbre de la
> partición**. Con 80 pacientes, un solo error mueve la exactitud 1,25 puntos. Elegir un modelo por
> una centésima de F1 sería sobreajustar la selección al conjunto de prueba.
>
> Por eso la comparación principal es la validación cruzada, y por eso reporto también Brier: la
> salida alimenta un sistema difuso que necesita probabilidades razonablemente calibradas, no solo
> un orden correcto.

*Si preguntan por la SVM:* está envuelta en `CalibratedClassifierCV` porque `SVC` no devuelve
probabilidades; sin calibrar, el módulo difuso recibiría números sin sentido.

## 7. Módulo 3 · Algoritmo genético (1:20)

> El AG está implementado desde cero, sin librerías evolutivas, para que cada operador sea
> inspeccionable. Cromosoma binario de 24 genes, población de 24 individuos, 12 generaciones,
> torneo de tamaño 3, cruce uniforme con probabilidad 0,85, mutación de un bit con probabilidad
> 1/24 y elitismo de dos.
>
> La aptitud es el F1 medio de una validación de 5 pliegues **menos una penalización de
> 0,005 · |ch|/24**. La penalización es pequeña a propósito: no busco el modelo más pequeño, busco
> evitar que acumule variables redundantes cuando el F1 es el mismo.
>
> Evaluó 254 subconjuntos en unos 267 segundos y redujo de 24 a **7 variables**: glucosa sanguínea,
> hemoglobina, densidad urinaria, hipertensión, diabetes, apetito y anemia.
>
> Y aquí está el resultado más interesante del trabajo: **el AG descartó la creatinina sérica**, que
> es el marcador que cualquier nefrólogo consideraría imprescindible. No es un fallo: con esta
> muestra, la hemoglobina, la glucosa y la densidad urinaria bastan para separar las clases, y la
> penalización favorece el subconjunto más pequeño. Es la prueba de que **el óptimo estadístico no
> coincide con el óptimo clínico**.

*Pausa obligatoria después de "descartó la creatinina".* Es la frase que el tribunal va a recordar.

## 8. Módulo 3 · Honestidad de los resultados (1:00)

> Ahora la parte que no favorece al sistema, y que decidí reportar tal cual.
>
> En validación cruzada el AG mejora: de 0,9926 a 0,9976. En prueba **empeora**: de 100 % a 97,96 %,
> porque comete dos falsos negativos. Con 80 pacientes, dos errores bastan para producir esa caída.
>
> La lectura honesta es que **el AG reduce el costo de recolección de variables —17 variables
> menos— pero no demuestra una mejora significativa en generalización**. Presentarlo de otro modo
> sería elegir la métrica que conviene.
>
> También separo dos cifras que suelen confundirse: el F1 interno del AG, 1,0000, viene de una sola
> validación de 5 pliegues con 110 árboles; la reevaluación con 5×3 pliegues y 400 árboles da
> 0,9976. Esa diferencia recuerda que la función de aptitud es una aproximación ruidosa.

## 9. Módulo 2 · Sistema difuso (1:20)

> El módulo difuso recibe tres entradas: la probabilidad del modelo, la creatinina y la
> hemoglobina. Las dos últimas son marcadores directos de función renal y de anemia asociada.
>
> Cada entrada se describe con conjuntos triangulares o trapezoidales, y la salida es una prioridad
> de 0 a 100 defusificada por centroide. Los cortes operativos son: menos de 40, baja; 40 a 65,
> media; 65 o más, alta.
>
> La base tiene 18 reglas, las combinaciones de las tres entradas, y codifica dos ideas clínicas.
> Primera: **una creatinina muy alta o una anemia severa escalan la prioridad aunque el modelo se
> equivoque o dude**. Segunda: **una probabilidad alta con laboratorio normal no justifica una
> derivación urgente**, porque puede ser un falso positivo y conviene confirmar.
>
> Esa asimetría es lo que diferencia al módulo de un umbral disfrazado. Y por eso la creatinina
> entra aquí directamente: aunque el AG la haya descartado, el conocimiento clínico la recupera.

## 10. Módulo 2 · Superficie de decisión (0:40)

> Esta es la superficie de prioridad en función de probabilidad y creatinina, para hemoglobina de 10
> y de 14.
>
> Es monótona creciente en las dos variables: más probabilidad o peor función renal, más prioridad.
> La anemia desplaza toda la superficie hacia arriba. Esa monotonía es una prueba de sensatez del
> diseño —no una validación clínica— y las pruebas unitarias la verifican numéricamente.

## 11. Integración · Casos (1:40)

> Aquí se ve el sistema funcionando sobre pacientes reales del conjunto de prueba. Cuatro casos.
>
> **Paciente 61:** creatinina de 32 mg/dL, un valor extremo pero real en el dataset. El modelo le da
> 0,99, la prioridad 80,1 y la conducta es derivación prioritaria. Correcto.
>
> **Paciente 224:** el modelo le asigna 0,27 y con un umbral de 0,5 se iría a su casa. Pero tiene
> creatinina de 2,2: el módulo difuso **lo sube de baja a media** y lo manda a consulta no urgente.
> Este es el valor del conocimiento experto.
>
> **Paciente 186:** tiene ERC confirmada, pero el modelo le da 0,44, su creatinina es 1,0 y la
> hemoglobina falta. La prioridad es 19,9, baja, y queda en **zona gris**. **El sistema no lo
> rescata, y lo digo explícitamente**: sin evidencia de laboratorio, la capa de conocimiento no
> puede inventar información. Lo único que hace bien es no fingir certeza.
>
> **Paciente 270:** sin ERC, probabilidad 0,15 %, prioridad 22,7, seguimiento en primaria.
>
> En los 80 pacientes, la prioridad media es 74,7 para los enfermos y 21,0 para los sanos; el AUC
> de la prioridad es 0,9927 frente a 0,9993 del modelo. La prioridad ordena un poco peor, pero gana
> en utilidad operativa: una conducta concreta y explícita para cada categoría.

*Este es el bloque que hay que ensayar más.* Si el tribunal solo recuerda una diapositiva, que sea
esta: muestra el acierto, el rescate y el límite, sin maquillaje.

## 12. Validación · Escenarios (0:50)

> El problema de evaluar el módulo difuso con pacientes reales es que el modelo es casi perfecto y
> deja pocos errores que corregir. Por eso añadí un **banco de escenarios contrafactuales**: seis
> combinaciones clínicas con la categoría esperada fijada **antes** de ejecutar el motor.
>
> Los seis producen la categoría esperada. El caso clave es "modelo subestima": probabilidad de 8 %
> y creatinina de 5,1. La prioridad resultante es 80,4, alta. Sin el módulo difuso, ese paciente se
> habría ido a seguimiento.
>
> El caso simétrico es "modelo alarmado": probabilidad de 94 % pero laboratorio normal. La prioridad
> queda en 50, media: no se deriva de urgencia sin confirmación.
>
> No son pacientes reales: son pruebas de caja blanca del conocimiento codificado. Y están en el
> repositorio, así que se pueden reproducir.

## 13. Limitaciones (0:40)

> Cuatro limitaciones, sin adornos.
>
> El dataset es pequeño y de una sola institución, India 2015: las métricas cercanas al 100 % no son
> extrapolables. Muchas variables —creatinina, albúmina, hemoglobina— son **consecuencias** de la
> ERC: el modelo reconoce un patrón, no descubre la enfermedad. No hay sexo, etnia ni nivel
> socioeconómico: la ausencia de esas variables no elimina el sesgo, lo vuelve invisible. Y falta
> validación externa, aprobación ética y auditoría por subgrupos antes de cualquier uso real.

## 14. Conclusiones (0:50)

> Cierro con la pregunta de reflexión del curso: **¿por qué es insuficiente confiar solo en la
> exactitud en decisiones críticas?**
>
> Porque la exactitud es un promedio que trata todos los errores como iguales y oculta tres cosas:
> el desbalance, el costo asimétrico y la incertidumbre. En este trabajo, 96,25 % de exactitud
> convivió con 3 pacientes con ERC no detectados. Y 0,44 y 0,04 producen la misma etiqueta con
> umbral 0,5, pero no deberían producir la misma conducta.
>
> **La integración con un módulo de conocimiento no arregla el modelo**: añade una capa de control
> que interpreta la salida, la confronta con evidencia independiente, hace explícitas las reglas y
> permite que el experto priorice. En este proyecto esa capa es el sistema difuso; en otro dominio
> podría ser un sistema experto o una matriz de costos. Lo importante es que la decisión final no
> sea un número sin contexto.
>
> Y la lección de diseño más transferible: **el modelo optimiza la predicción, el conocimiento
> impone las restricciones clínicas**. El AG descartó la creatinina; el módulo difuso la recuperó.

## 15. Cierre

> Gracias. El repositorio con el código, los datos, las figuras y las pruebas está en pantalla.
> Quedo atento a sus preguntas.

---

# Preparación de preguntas (5 minutos)

## Sobre los resultados

**¿Un F1 de 100 % no indica fuga de información?**
No. El conjunto de prueba no participó en nada: el AG y la validación cruzada se ejecutaron solo
sobre el 80 % de entrenamiento, y el pipeline se ajusta dentro de cada pliegue. La causa es otra: el
dataset es pequeño y muchas variables son manifestaciones de la enfermedad. Por eso reporto también
la validación cruzada, que es más conservadora (0,9926 ± 0,0098), y por eso el modelo con AG baja a
97,96 % en prueba.

**¿La mejora del AG es estadísticamente significativa?**
No lo demuestro, y lo digo en el informe. Con 15 pliegues y 80 pacientes de prueba no hay potencia
para detectar diferencias de dos centésimas. La conclusión es que el AG reduce variables sin
degradar el desempeño de forma apreciable, no que sea superior.

**¿Por qué el AG descartó la creatinina, si es el marcador clínico clave?**
Porque la función de aptitud solo mide F1 sobre esta muestra, donde la hemoglobina y la densidad
urinaria ya separan las clases, y la penalización por parsimonia empuja a subconjuntos pequeños. Es
un ejemplo de que el óptimo estadístico no es el óptimo clínico. La respuesta de diseño no fue
forzar al AG, sino **darle la creatinina al módulo difuso por otra vía**.

**¿Por qué no usó validación anidada?**
Es una limitación real. El AG hace su propia selección interna por pliegue, pero los
hiperparámetros de los modelos se fijaron a priori, no se optimizaron. Una comparación más rigurosa
usaría validación anidada; queda como trabajo futuro.

## Sobre el diseño

**¿Por qué un sistema difuso y no un sistema experto con reglas duras?**
Porque las variables clínicas son continuas y los umbrales no son fronteras nítidas: una creatinina
de 1,29 y otra de 1,31 no deberían producir conductas distintas. La lógica difusa da transiciones
suaves y una salida graduada, que es lo que se necesita para **priorizar**. Un sistema experto
booleano habría sido más fácil de auditar, pero más frágil en los límites. Además, el difuso
convierte una probabilidad en una prioridad, que es exactamente la interfaz que faltaba.

**¿Cómo eligió los cortes 40 y 65 y los umbrales 0,40–0,60?**
Son decisiones de diseño, no parámetros aprendidos. Los fijé antes de ver los resultados y están
centralizados en `config.py` y en `fuzzy.py` para que puedan cambiarse sin tocar la lógica. En un
despliegue real deberían calibrarse con el servicio de nefrología, según su capacidad y su costo de
falso negativo.

**¿Cómo evita que el sistema sustituya al clínico?**
El sistema no emite diagnóstico. Emite prioridad, conducta y alertas, con la incertidumbre
explícita (zona gris, confianza). La decisión final y la responsabilidad son del profesional. Es
una herramienta de triaje, no de diagnóstico autónomo.

**¿Qué pasa si faltan creatinina o hemoglobina?**
El pipeline las imputa para el modelo y añade un indicador de ausencia. El módulo difuso recibe el
valor imputado, y el caso 186 muestra el efecto: sin evidencia de laboratorio, la prioridad es baja
y el sistema marca zona gris. No inventa certeza.

## Sobre la implementación

**¿Cómo garantiza la reproducibilidad?**
Semilla global 42, partición estratificada fija, pipeline serializado con joblib y todos los
resultados en `results/resultados_tc.json`. `python scripts/run_pipeline.py` regenera métricas y
figuras; `--fast` reduce el presupuesto del AG. Hay 14 pruebas unitarias que verifican desde la
lectura del ARFF hasta la monotonía del motor difuso.

**¿Por qué tres modelos y no más?**
Porque cubren tres sesgos inductivos distintos: lineal (regresión logística), de margen (SVM) y de
ensamble (bosque aleatorio). Añadir un cuarto modelo con el mismo sesgo no habría aportado
información nueva; el objetivo era comparar familias, no acumular algoritmos.

**¿Por qué el bosque aleatorio y no la SVM, si la diferencia es mínima?**
Por estabilidad entre pliegues (menor desviación), por el Brier competitivo y porque permite
importancia por impureza, que uso para interpretar el modelo final. La SVM calibrada queda como
alternativa razonable si se prioriza un modelo más compacto.

**¿Qué hizo con la IA generativa?**
La declaré en el informe. La usé como apoyo para depuración, código repetitivo y sugerencias de
redacción. Revisé y validé todos los números contra la ejecución real, y la interpretación clínica
y las decisiones de diseño son mías.

**¿Cómo lo desplegaría en un hospital?**
Como servicio que consume la historia clínica, con el pipeline congelado y versionado, registro de
auditoría de cada recomendación, validación externa previa y auditoría de equidad por subgrupos.
Nada de esto está resuelto en el trabajo y lo presento como trabajo futuro.

---

# Checklist técnico antes de la defensa

- [ ] PDF del informe en el escritorio y abierto una vez para comprobar fuentes.
- [ ] PDF de diapositivas en modo presentación (16:9) y probado en el proyector.
- [ ] Repositorio publicado y **URL real sustituida** en el informe y en las diapositivas
      (`TC_REPO_URL` o edición directa; regenerar PDF después).
- [ ] `python scripts/run_pipeline.py --fast` ejecutado en limpio, sin errores.
- [ ] `python -m unittest discover -s tests -v` con 14 pruebas en verde.
- [ ] `results/demo_decisiones.csv` generado y abierto por si preguntan por casos.
- [ ] Cronómetro: ensayo completo ≤ 15:00; recorte previsto en diapositivas 9 y 13.
