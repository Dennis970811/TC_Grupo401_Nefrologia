# -*- coding: utf-8 -*-
"""Configuración central del Sistema de Apoyo a la Decisión (SAD-ERC).

Todas las rutas son relativas a la raíz del repositorio, de modo que el
proyecto sea reproducible en cualquier máquina.
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = RESULTS_DIR / "models"

RAW_ARFF = RAW_DIR / "chronic_kidney_disease_full.arff"
RESULTS_JSON = RESULTS_DIR / "resultados_tc.json"
CLEAN_CSV = RESULTS_DIR / "dataset_limpio.csv"

for _d in (RESULTS_DIR, FIGURES_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Reproducibilidad
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
CV_REPEATS = 3

# ---------------------------------------------------------------------------
# Variables del dataset UCI Chronic Kidney Disease
# ---------------------------------------------------------------------------
TARGET = "class"
ID_COL = "id_paciente"

# Variables continuas originales
NUMERIC_FEATURES = [
    "age", "bp", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wbcc", "rbcc",
]

# Variables ordinales (categorías numéricas ordenadas)
ORDINAL_FEATURES = ["sg", "al", "su"]

# Variables nominales binarias
BINARY_FEATURES = [
    "rbc", "pc", "pcc", "ba", "htn", "dm", "cad", "appet", "pe", "ane",
]

FEATURES = NUMERIC_FEATURES + ORDINAL_FEATURES + BINARY_FEATURES

# Nombres legibles para el informe y la consola
FEATURE_LABELS = {
    "age": "Edad (años)",
    "bp": "Presión arterial (mm Hg)",
    "sg": "Densidad específica de la orina",
    "al": "Albúmina en orina (0-5)",
    "su": "Azúcar en orina (0-5)",
    "rbc": "Glóbulos rojos (normal/anormal)",
    "pc": "Células pus (normal/anormal)",
    "pcc": "Grumos de células pus (presente/ausente)",
    "ba": "Bacterias (presente/ausente)",
    "bgr": "Glucosa sanguínea aleatoria (mg/dL)",
    "bu": "Urea sanguínea (mg/dL)",
    "sc": "Creatinina sérica (mg/dL)",
    "sod": "Sodio sérico (mEq/L)",
    "pot": "Potasio sérico (mEq/L)",
    "hemo": "Hemoglobina (g/dL)",
    "pcv": "Hematocrito (%)",
    "wc": "Leucocitos (células/µL)",
    "rc": "Glóbulos rojos (millones/µL)",
    "wbcc": "Leucocitos (células/µL)",
    "rbcc": "Glóbulos rojos (millones/µL)",
    "htn": "Hipertensión arterial",
    "dm": "Diabetes mellitus",
    "cad": "Enfermedad arterial coronaria",
    "appet": "Apetito",
    "pe": "Edema periférico",
    "ane": "Anemia",
}

# Umbrales clínicos usados por el módulo difuso y las alertas
UMBRAL_PROBABILIDAD = 0.50
UMBRAL_CREATININA_ALTA = 1.30      # mg/dL (referencia aproximada adulto)
UMBRAL_HEMOGLOBINA_BAJA = 12.0     # g/dL
