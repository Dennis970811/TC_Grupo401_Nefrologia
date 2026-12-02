# SAD-ERC · Sistema de Apoyo a la Decisión para el tamizaje de Enfermedad Renal Crónica

Trabajo de Curso de **Inteligencia Artificial y Aprendizaje Automático**  
Universidad de las Ciencias Informáticas · Grupo 401  
Autor: **Dennis A. Rodríguez Larramendi**

Sistema inteligente que integra tres paradigmas de la IA para apoyar la
priorización de pacientes con sospecha de Enfermedad Renal Crónica (ERC):

| Módulo | Técnica | Función dentro del sistema |
|---|---|---|
| 1. Aprendizaje automático | Regresión logística, SVM (RBF) y Random Forest con validación cruzada | Estima la probabilidad de ERC a partir de 24 variables clínicas |
| 2. Conocimiento e incertidumbre | Sistema de inferencia difusa Mamdani (scikit-fuzzy) | Combina la probabilidad del modelo con creatinina y hemoglobina para emitir una prioridad y una conducta |
| 3. Búsqueda y optimización | Algoritmo genético implementado desde cero | Selecciona el subconjunto de variables que maximiza el F1 por validación cruzada |

La salida no es solo una etiqueta: es una **recomendación clínica explicable**
con nivel de prioridad, alertas de laboratorio, zona de incertidumbre y reglas
difusas activadas.

---

## 1. Problema y motivación

La ERC suele diagnosticarse tarde porque las primeras etapas son asintomáticas.
Un modelo que solo maximice *accuracy* puede parecer excelente y, sin embargo,
dejar escapar pacientes enfermos. Este proyecto prioriza el **recall de la clase
ERC** y el **F1**, incorpora el costo asimétrico de los errores y añade una capa
de conocimiento clínico que puede corregir al modelo cuando los marcadores de
laboratorio son alarmantes.

El sistema está pensado como **apoyo**, nunca como sustituto del juicio médico.

---

## 2. Dataset

- **Nombre:** Chronic Kidney Disease (early stage), UCI Machine Learning Repository.
- **Instancias:** 400 pacientes (250 con ERC, 150 sin ERC).
- **Variables:** 24 predictoras (11 numéricas, 3 ordinales y 10 binarias).
- **Calidad:** 1.012 celdas faltantes (10,1 %), 24 variables con algún faltante,
  sin duplicados. El archivo original presenta tres líneas con una coma extra;
  el lector `src/tc_system/data.py` las corrige de forma explícita.
- **Fuente:** <https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease>
- **Citación:** Rubini, L. J., & Eswaran, P. (2015). *Chronic Kidney Disease
  Dataset*. UCI Machine Learning Repository.

El archivo `data/raw/chronic_kidney_disease_full.arff` se incluye para que el
proyecto sea reproducible sin descargas adicionales.

---

## 3. Arquitectura

```
Paciente (24 variables)
        │
        ▼
┌─────────────────────────────┐
│ Preprocesamiento            │  imputación (mediana/moda) + indicadores
│ (ajustado solo con train)   │  winsorización 1–99 % + estandarización
└─────────────┬───────────────┘
              │  variables seleccionadas por el AG
              ▼
┌─────────────────────────────┐
│ Módulo 1 · ML               │  LogReg / SVM-RBF / Random Forest
│ probabilidad P(ERC)         │  CV 5×3 + hold-out 20 %
└─────────────┬───────────────┘
              │ P(ERC)
              ▼
┌─────────────────────────────┐
│ Módulo 2 · Difuso           │  entradas: P(ERC), creatinina, hemoglobina
│ prioridad 0–100             │  18 reglas Mamdani, defusificación centroide
└─────────────┬───────────────┘
              │
              ▼
   Prioridad + conducta + alertas + explicación
              ▲
              │
┌─────────────┴───────────────┐
│ Módulo 3 · AG               │  selección de variables maximizando F1
│ cromosoma de 24 bits        │  torneo, cruce uniforme, mutación, elitismo
└─────────────────────────────┘
```

El AG no es un experimento aislado: define el conjunto de variables que usa el
modelo final. El modelo entrega la probabilidad y el módulo difuso la convierte
en una decisión operativa. Esa es la cohesión que exige el Trabajo de Curso.

---

## 4. Estructura del repositorio

```
TC_Grupo401_Rodriguez_Nefrologia/
├── data/raw/                  # Dataset original ARFF + ficha
├── src/tc_system/
│   ├── config.py              # Rutas, variables, semilla, umbrales
│   ├── data.py                # Lectura ARFF, limpieza, auditoría, split
│   ├── preprocessing.py       # Imputación, winsorización, escalado
│   ├── ml.py                  # Modelos, CV, métricas, importancia
│   ├── ga.py                  # Algoritmo genético desde cero
│   ├── fuzzy.py               # Sistema Mamdani + reglas + gráficos
│   ├── integration.py         # Orquestación ML → difuso → decisión
│   └── plots.py               # Figuras del informe y la defensa
├── scripts/
│   ├── run_pipeline.py        # Reproduce todo el sistema
│   └── demo_sistema.py        # Ejecuta casos demostrativos
├── tests/                     # Pruebas unitarias (unittest)
├── results/                   # JSON, figuras y modelo entrenado
├── report/                    # HTML y PDF del informe
├── defensa/                   # Diapositivas y guion de defensa
├── requirements.txt
└── README.md
```

---

## 5. Instalación y ejecución

```bash
# 1. Clonar y entrar al proyecto
git clone https://github.com/Dennis970811/TC_Grupo401_Nefrologia.git
cd TC_Grupo401_Rodriguez_Nefrologia

# 2. Crear entorno virtual (opcional pero recomendado)
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Reproducir el pipeline completo
python scripts/run_pipeline.py

# 5. Ejecutar la demostración de casos
python scripts/demo_sistema.py
```

La semilla global es **42**. La corrida completa tarda unos minutos porque el
AG evalúa cientos de subconjuntos con validación cruzada. Para una prueba rápida:

```bash
python scripts/run_pipeline.py --fast
```

### Salidas

- `results/resultados_tc.json`: métricas, historial del AG, reglas, casos y resumen.
- `results/figures/*.png`: figuras listas para el informe.
- `results/models/modelo_final.joblib`: pipeline entrenado.
- `results/demo_decisiones.csv`: tabla de decisiones del demo.

---

## 6. Resultados principales

Ejecución reproducible con semilla 42 (`results/resultados_tc.json`):

| Modelo | F1 CV (media ± desv.) | Recall CV | AUC CV | F1 test |
|---|---|---|---|---|
| Regresión logística | 0,9785 ± 0,0183 | 0,9600 | 0,9994 | 96,91 % |
| SVM (RBF) | 0,9903 ± 0,0159 | 0,9983 | 0,9991 | 97,96 % |
| **Random Forest** | **0,9926 ± 0,0098** | **0,9983** | 0,9991 | **100,00 %** |
| **Random Forest + AG (7 variables)** | **0,9976 ± 0,0076** | **0,9976** | 0,9991 | 97,96 % |

- Variables originales: **24**; variables seleccionadas por el AG: **7**
  (`bgr`, `hemo`, `sg`, `htn`, `dm`, `appet`, `ane`).
- El AG mejora el F1 de validación cruzada, pero en el conjunto de prueba el F1 baja de 100 %
  a 97,96 % (dos falsos negativos sobre 80 pacientes). El resultado se reporta tal cual: la
  ganancia en CV no se traduce necesariamente en generalización.
- El módulo difuso reclasifica 1 de esos 2 falsos negativos de prioridad baja a media y
  etiqueta al otro como zona gris. Los 6 escenarios contrafactuales de estrés producen la
  categoría esperada.
- El sistema final combina el modelo con mayor F1 y el motor difuso.

Los valores definitivos se generan en `results/resultados_tc.json` y se discuten
en el informe (`report/TC_Grupo401_Rodriguez_Nefrologia.pdf`).

---

## 7. Pruebas

```bash
python -m unittest discover -s tests -v
```

Las pruebas cubren:

- lectura y auditoría del dataset;
- ausencia de valores nulos tras el preprocesamiento;
- rango y monotonía del sistema difuso;
- validez de cromosomas y operadores del AG.

---

## 8. Consideraciones éticas y limitaciones

- **Datos públicos y anonimizados.** El dataset no contiene identificadores
  personales; aun así, se trata como información clínica sensible.
- **No es un dispositivo médico.** El sistema es un prototipo académico de
  apoyo a la decisión. No sustituye la valoración de un profesional.
- **Sesgo de muestra.** Los datos provienen de una población concreta (India,
  2015) y 400 pacientes. Los resultados no son directamente extrapolables.
- **Calibración probabilística.** El módulo difuso usa `predict_proba`; un
  modelo mal calibrado puede producir prioridades engañosas. Se reporta Brier
  y se marca la zona gris (0,40–0,60) para no ocultar la incertidumbre.
- **Variables ausentes.** La imputación por mediana/moda es razonable para un
  prototipo, pero en producción convendría un modelo de imputación múltiple y
  un análisis de sensibilidad.
- **Validación externa pendiente.** Antes de cualquier uso real se requiere
  validación prospectiva, aprobación ética y auditoría de equidad.

---

## 9. Uso de herramientas de IA generativa

Se utilizó un asistente de IA (OpenCode) como apoyo para depuración, generación
de código repetitivo y sugerencias de redacción. El autor revisó y validó
todos los resultados, la interpretación clínica y las decisiones de diseño, y
asume la responsabilidad total sobre el contenido.

---

## 10. Referencias

- Géron, A. (2019). *Hands-On Machine Learning with Scikit-Learn, Keras, and
  TensorFlow* (2.ª ed.). O'Reilly Media.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python.
  *Journal of Machine Learning Research, 12*, 2825–2830.
- Rubini, L. J., & Eswaran, P. (2015). *Chronic Kidney Disease Dataset*. UCI.
- Russell, S., & Norvig, P. (2020). *Artificial Intelligence: A Modern
  Approach* (4.ª ed.). Pearson.
- Scikit-fuzzy documentation: <https://pythonhosted.org/scikit-fuzzy/>
