# -*- coding: utf-8 -*-
"""Demostración del sistema integrado sobre casos del conjunto de prueba.

Ejemplos:
    python scripts/demo_sistema.py
    python scripts/demo_sistema.py --json "{\"age\": 62, \"bp\": 90, \"sc\": 4.5, \"hemo\": 9.2}"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tc_system import config as C  # noqa: E402
from tc_system.data import clean_data, load_raw, split_data  # noqa: E402
from tc_system.integration import (  # noqa: E402
    DecisionSupportSystem,
    reference_from_training,
)


def build_system() -> tuple[DecisionSupportSystem, pd.DataFrame, pd.Series, pd.Series]:
    meta = json.loads((C.MODELS_DIR / "variables_seleccionadas.json").read_text(encoding="utf-8"))
    model = joblib.load(C.MODELS_DIR / "modelo_final.joblib")
    clean = clean_data(load_raw(C.RAW_ARFF))
    X_train, X_test, y_train, y_test = split_data(clean)
    system = DecisionSupportSystem(
        model,
        reference=reference_from_training(X_train),
        features=meta["variables"],
    )
    return system, X_test, y_test, X_train


def main():
    parser = argparse.ArgumentParser(description="Demo del SAD-ERC")
    parser.add_argument(
        "--json",
        type=str,
        default=None,
        help="Paciente en JSON con las 24 variables (las ausentes se imputan).",
    )
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    system, X_test, y_test, _ = build_system()

    if args.json:
        paciente = json.loads(args.json)
        decision = system.decide(paciente)
        print(json.dumps(decision.to_dict(), ensure_ascii=False, indent=2))
        return

    casos = system.casos_demostracion(X_test, y_test, max_casos=8)
    columnas = [
        "paciente", "real", "edad", "creatinina", "hemoglobina",
        "probabilidad_ml", "prioridad", "categoria", "zona_gris", "conducta",
    ]
    tabla = casos[columnas].copy()
    tabla["real"] = tabla["real"].map({1: "ERC", 0: "No ERC"})
    print("\nCasos demostrativos (conjunto de prueba):\n")
    print(tabla.to_string(index=False))

    salida = C.RESULTS_DIR / "demo_decisiones.csv"
    casos.to_csv(salida, index=False, encoding="utf-8")
    print(f"\nTabla completa guardada en: {salida}")


if __name__ == "__main__":
    main()
