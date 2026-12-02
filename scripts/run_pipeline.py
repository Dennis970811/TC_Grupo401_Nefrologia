# -*- coding: utf-8 -*-
"""Ejecuta el pipeline completo del SAD-ERC y genera resultados y figuras.

Uso:
    python scripts/run_pipeline.py            # pipeline completo
    python scripts/run_pipeline.py --fast     # GA más corto (para pruebas)

Salidas principales:
    results/resultados_tc.json
    results/dataset_limpio.csv
    results/models/modelo_final.joblib
    results/figures/*.png
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Permite ejecutar el script sin instalar el paquete
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tc_system import config as C  # noqa: E402
from tc_system.data import audit, clean_data, load_raw, save_clean, split_data  # noqa: E402
from tc_system.fuzzy import FuzzyEngine  # noqa: E402
from tc_system.ga import GeneticSelector  # noqa: E402
from tc_system.integration import (  # noqa: E402
    DecisionSupportSystem,
    reference_from_training,
)
from tc_system.ml import (  # noqa: E402
    build_models,
    evaluate_cv,
    evaluate_models,
    fit_and_evaluate_holdout,
    get_feature_importance,
    save_model,
)
from tc_system.preprocessing import build_pipeline, build_preprocessor  # noqa: E402
from tc_system import plots  # noqa: E402

logger = logging.getLogger("tc")


def to_python(obj: Any) -> Any:
    """Convierte tipos de numpy/pandas a tipos serializables en JSON."""
    if isinstance(obj, dict):
        return {str(k): to_python(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_python(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, pd.Series):
        return to_python(obj.to_dict())
    if isinstance(obj, pd.DataFrame):
        return to_python(obj.to_dict(orient="records"))
    return obj


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")


def main(fast: bool = False) -> dict[str, Any]:
    t_start = time.perf_counter()
    setup_logging()
    logger.info("Inicio del pipeline SAD-ERC")

    # ------------------------------------------------------------------
    # 1. Datos
    # ------------------------------------------------------------------
    raw = load_raw(C.RAW_ARFF)
    clean = clean_data(raw)
    save_clean(clean, C.CLEAN_CSV)
    data_audit = audit(clean)
    logger.info(
        "Datos: %d pacientes, %d variables, %.1f%% ERC, %d celdas faltantes (%.1f%%)",
        data_audit["n_pacientes"], data_audit["n_variables"],
        data_audit["pct_ckd"] * 100, data_audit["celdas_faltantes"],
        data_audit["pct_celdas_faltantes"] * 100,
    )

    X_train, X_test, y_train, y_test = split_data(clean)
    logger.info("Partición: train=%d, test=%d", len(X_train), len(X_test))

    # ------------------------------------------------------------------
    # 2. EDA y arquitectura
    # ------------------------------------------------------------------
    plots.plot_eda(clean, data_audit, C.FIGURES_DIR / "fig_eda.png")
    plots.plot_clinico(clean, C.FIGURES_DIR / "fig_clinico.png")
    plots.plot_arquitectura(C.FIGURES_DIR / "fig_arquitectura.png")
    logger.info("Figuras de EDA y arquitectura generadas")

    # ------------------------------------------------------------------
    # 3. Módulo 1: comparación de modelos (línea base)
    # ------------------------------------------------------------------
    logger.info("Evaluando modelos supervisados (CV 5x3 + hold-out)...")
    evaluated = evaluate_models(X_train, y_train, X_test, y_test)
    best_baseline_name = evaluated["_mejor"]
    logger.info("Mejor modelo base: %s (F1 CV=%.4f)",
                best_baseline_name, evaluated[best_baseline_name]["cv"]["f1"]["media"])

    baseline_json = {
        name: {"cv": data["cv"], "holdout": data["holdout"]}
        for name, data in evaluated.items() if not name.startswith("_")
    }
    fitted_models = {
        name: data["modelo"] for name, data in evaluated.items() if not name.startswith("_")
    }

    probs_baseline = {
        name: model.predict_proba(X_test)[:, 1]
        for name, model in fitted_models.items()
    }
    plots.plot_model_comparison(baseline_json, C.FIGURES_DIR / "fig_modelos.png")
    plots.plot_roc_pr(y_test, probs_baseline, C.FIGURES_DIR / "fig_roc_pr.png")
    logger.info("Figuras de modelos generadas")

    # ------------------------------------------------------------------
    # 4. Módulo 3: algoritmo genético
    # ------------------------------------------------------------------
    logger.info("Ejecutando algoritmo genético de selección de variables...")
    ga = GeneticSelector(
        feature_names=list(X_train.columns),
        population_size=20 if fast else 24,
        generations=4 if fast else 12,
        random_state=C.RANDOM_STATE,
    )
    ga_result = ga.run(X_train, y_train)
    logger.info(
        "AG: %d variables, aptitud=%.4f, F1 CV=%.4f, %d evaluaciones, %.1fs",
        len(ga_result.best_features), ga_result.best_fitness,
        ga_result.best_cv_f1, ga_result.evaluations, ga_result.elapsed_s,
    )
    logger.info("Variables seleccionadas: %s", ", ".join(ga_result.best_features))
    plots.plot_ga(ga_result, C.FIGURES_DIR / "fig_ga.png")

    # ------------------------------------------------------------------
    # 5. Reevaluación sobre el subconjunto del AG
    # ------------------------------------------------------------------
    logger.info("Reevaluando los tres modelos sobre el subconjunto del AG...")
    selected = ga_result.best_features
    num_sel = [f for f in selected if f in C.NUMERIC_FEATURES + C.ORDINAL_FEATURES]
    cat_sel = [f for f in selected if f in C.BINARY_FEATURES]
    prep_ga = build_preprocessor(num_sel, cat_sel)

    ga_models: dict[str, Any] = {}
    ga_json: dict[str, Any] = {}
    for name, estimator in build_models().items():
        pipe = build_pipeline(estimator, prep_ga)
        cv_res = evaluate_cv(pipe, X_train[selected], y_train)
        fitted, hold = fit_and_evaluate_holdout(
            pipe, X_train[selected], y_train, X_test[selected], y_test
        )
        ga_models[name] = fitted
        ga_json[name] = {"cv": cv_res, "holdout": hold}

    best_ga_name = max(ga_json, key=lambda k: ga_json[k]["cv"]["f1"]["media"])
    best_ga = ga_models[best_ga_name]
    best_ga_hold = ga_json[best_ga_name]["holdout"]
    best_base_hold = baseline_json[best_baseline_name]["holdout"]
    logger.info(
        "Mejor modelo con AG: %s (F1 CV=%.4f, F1 test=%.4f)",
        best_ga_name, ga_json[best_ga_name]["cv"]["f1"]["media"],
        best_ga_hold["f1"],
    )

    probs_ga = best_ga.predict_proba(X_test[selected])[:, 1]
    plots.plot_confusion(
        y_test,
        {
            f"Línea base: {best_baseline_name}": probs_baseline[best_baseline_name],
            f"AG ({len(selected)} var.): {best_ga_name}": probs_ga,
        },
        C.FIGURES_DIR / "fig_matrices.png",
    )

    # Importancia de variables del modelo final
    importance = get_feature_importance(best_ga, X_test[selected], y_test)
    plots.plot_feature_importance(importance, C.FIGURES_DIR / "fig_importancia.png")

    # ------------------------------------------------------------------
    # 6. Módulo 2: sistema difuso
    # ------------------------------------------------------------------
    logger.info("Construyendo y evaluando el módulo difuso...")
    fuzzy = FuzzyEngine()
    fuzzy.plot_memberships(C.FIGURES_DIR / "fig_membresias.png")
    fuzzy.plot_surface(C.FIGURES_DIR / "fig_superficie.png")

    # ------------------------------------------------------------------
    # 7. Integración end-to-end
    # ------------------------------------------------------------------
    logger.info("Integrando ML + difuso + AG...")
    system = DecisionSupportSystem(
        best_ga,
        fuzzy=fuzzy,
        reference=reference_from_training(X_train),
        features=selected,
    )
    cases = system.casos_demostracion(X_test, y_test, max_casos=9)
    integration_summary = system.resumen_integracion(X_test, y_test)
    escenarios = system.escenarios_estres()
    integration_summary["escenarios_ok"] = int(escenarios["cumple"].sum())
    integration_summary["escenarios_total"] = int(len(escenarios))
    plots.plot_decisions(cases, C.FIGURES_DIR / "fig_decisiones.png")

    # ------------------------------------------------------------------
    # 8. Persistencia
    # ------------------------------------------------------------------
    save_model(best_ga, C.MODELS_DIR / "modelo_final.joblib")
    (C.MODELS_DIR / "variables_seleccionadas.json").write_text(
        json.dumps({
            "variables": selected,
            "modelo": best_ga_name,
            "mejor_modelo_base": best_baseline_name,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    case_records = []
    for _, row in cases.iterrows():
        d = row.to_dict()
        case_records.append(d)

    results = {
        "meta": {
            "titulo": "SAD-ERC: Sistema de Apoyo a la Decisión para ERC",
            "version": "1.0.0",
            "semilla": C.RANDOM_STATE,
            "fecha_ejecucion": time.strftime("%Y-%m-%d %H:%M:%S"),
            "tiempo_total_s": None,
        },
        "dataset": data_audit,
        "particion": {
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "n_ckd_train": int(y_train.sum()),
            "n_ckd_test": int(y_test.sum()),
        },
        "modelos_base": baseline_json,
        "mejor_modelo_base": best_baseline_name,
        "ga": {
            "variables": selected,
            "n_variables": len(selected),
            "mejor_aptitud": ga_result.best_fitness,
            "mejor_f1_cv": ga_result.best_cv_f1,
            "historial": ga_result.history.to_dict(orient="records"),
            "frecuencia_variables": ga_result.feature_frequency,
            "evaluaciones": ga_result.evaluations,
            "aciertos_cache": ga_result.cache_hits,
            "tiempo_s": ga_result.elapsed_s,
            "parametros": ga_result.params,
        },
        "modelos_ga": ga_json,
        "mejor_modelo_ga": best_ga_name,
        "comparacion": {
            "linea_base": {
                "modelo": best_baseline_name,
                "n_variables": len(C.FEATURES),
                "cv": baseline_json[best_baseline_name]["cv"],
                "holdout": best_base_hold,
            },
            "con_ag": {
                "modelo": best_ga_name,
                "n_variables": len(selected),
                "cv": ga_json[best_ga_name]["cv"],
                "holdout": best_ga_hold,
            },
        },
        "importancias": importance.to_dict(orient="records"),
        "fuzzy": {
            "reglas": fuzzy.rule_table,
            "conductas": {
                "baja": "Seguimiento en atención primaria",
                "media": "Consulta nefrológica no urgente",
                "alta": "Derivación nefrológica prioritaria",
            },
            "casos": case_records,
            "escenarios": escenarios.to_dict(orient="records"),
            "resumen": integration_summary,
        },
        "integracion": integration_summary,
    }
    results["meta"]["tiempo_total_s"] = time.perf_counter() - t_start
    C.RESULTS_JSON.write_text(
        json.dumps(to_python(results), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    logger.info("Resultados: %s", C.RESULTS_JSON)
    logger.info("Figuras: %s", C.FIGURES_DIR)
    logger.info("Modelo final: %s", C.MODELS_DIR / "modelo_final.joblib")
    logger.info("Tiempo total: %.1f s", results["meta"]["tiempo_total_s"])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline SAD-ERC")
    parser.add_argument("--fast", action="store_true", help="Ejecución corta para pruebas")
    args = parser.parse_args()
    main(fast=args.fast)
