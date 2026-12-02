# -*- coding: utf-8 -*-
"""Módulo 1: modelado supervisado, validación y métricas.

Se comparan tres familias de clasificadores con el mismo preprocesamiento:
regresión logística, máquina de vectores de soporte (RBF) y bosque aleatorio.
La métrica principal es el F1 de la clase positiva (ERC), acompañada de
recall, AUC y Brier para evaluar también la calidad probabilística.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.svm import SVC

from . import config as C
from .preprocessing import build_pipeline, feature_names


SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "f1_macro": "f1_macro",
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
    "brier": "neg_brier_score",
}


def build_models(random_state: int = C.RANDOM_STATE) -> dict[str, Any]:
    """Devuelve los estimadores base, sin preprocesamiento."""
    return {
        "Regresión logística": LogisticRegression(
            max_iter=4000,
            class_weight="balanced",
            solver="liblinear",
            random_state=random_state,
        ),
        "SVM (RBF)": CalibratedClassifierCV(
            estimator=SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                class_weight="balanced",
                random_state=random_state,
            ),
            method="sigmoid",
            cv=5,
            ensemble=False,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def make_cv(random_state: int = C.RANDOM_STATE):
    return RepeatedStratifiedKFold(
        n_splits=C.CV_FOLDS, n_repeats=C.CV_REPEATS, random_state=random_state
    )


def evaluate_cv(pipeline, X: pd.DataFrame, y: pd.Series, cv=None) -> dict[str, Any]:
    """Validación cruzada repetida estratificada.

    Devuelve media y desviación de cada métrica, además del tiempo de ajuste.
    """
    cv = cv or make_cv()
    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring=SCORING,
        n_jobs=1,
        error_score="raise",
        return_train_score=False,
    )
    out: dict[str, Any] = {}
    for key in SCORING:
        values = np.asarray(scores[f"test_{key}"], dtype=float)
        if key == "brier":
            values = -values  # se guarda el Brier positivo
        out[key] = {
            "media": float(np.mean(values)),
            "std": float(np.std(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }
    out["fit_time_mean"] = float(np.mean(scores["fit_time"]))
    out["n_pliegues"] = int(len(scores["fit_time"]))
    return out


def binary_metrics(y_true, prob, threshold: float = 0.5) -> dict[str, Any]:
    """Métricas binarias y matriz de confusión para un umbral dado."""
    prob = np.asarray(prob, dtype=float)
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, pred, average="binary", pos_label=1, zero_division=0
    )
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, pred, average="macro", zero_division=0
    )
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "precision_macro": float(p_macro),
        "recall_macro": float(r_macro),
        "f1_macro": float(f1_macro),
        "roc_auc": float(roc_auc_score(y_true, prob)),
        "average_precision": float(average_precision_score(y_true, prob)),
        "brier": float(brier_score_loss(y_true, prob)),
        "log_loss": float(log_loss(y_true, prob)),
        "matriz": {
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "filas_reales": [[int(tn), int(fp)], [int(fn), int(tp)]],
        },
        "n": int(len(y_true)),
    }


def fit_and_evaluate_holdout(
    pipeline, X_train, y_train, X_test, y_test, threshold: float = 0.5
) -> tuple[Any, dict[str, Any]]:
    """Ajusta en entrenamiento y evalúa una sola vez en prueba."""
    import time

    model = clone(pipeline)
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    elapsed = time.perf_counter() - t0
    prob = model.predict_proba(X_test)[:, 1]
    metrics = binary_metrics(y_test, prob, threshold=threshold)
    metrics["reporte_por_clase"] = classification_report(
        y_test,
        (prob >= threshold).astype(int),
        target_names=["No ERC", "ERC"],
        output_dict=True,
        zero_division=0,
    )
    metrics["tiempo_ajuste_s"] = float(elapsed)
    return model, metrics


def evaluate_models(
    X_train, y_train, X_test, y_test, cv=None, threshold: float = 0.5
) -> dict[str, Any]:
    """Evalúa todos los modelos con CV y hold-out.

    Retorna un diccionario serializable con los resultados de cada modelo.
    """
    results: dict[str, Any] = {}
    for name, estimator in build_models().items():
        pipe = build_pipeline(estimator)
        cv_res = evaluate_cv(pipe, X_train, y_train, cv=cv)
        fitted, hold = fit_and_evaluate_holdout(
            pipe, X_train, y_train, X_test, y_test, threshold=threshold
        )
        results[name] = {
            "cv": cv_res,
            "holdout": hold,
            "modelo": fitted,
        }
    best = max(results, key=lambda k: results[k]["cv"]["f1"]["media"])
    results["_mejor"] = best
    return results


def get_feature_importance(model, X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
    """Importancia de variables del modelo final.

    Usa ``feature_importances_`` para modelos de árboles y permutación para
    el resto. La permutación se calcula sobre el conjunto de prueba, por lo
    que es una medida descriptiva y no interviene en el ajuste.
    """
    from sklearn.inspection import permutation_importance

    names = feature_names(model)
    estimator = model.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=float)
    else:
        perm = permutation_importance(
            model, X_test, y_test, n_repeats=20,
            random_state=C.RANDOM_STATE, scoring="f1",
        )
        values = np.asarray(perm.importances_mean, dtype=float)
    df = pd.DataFrame({"variable": names, "importancia": values})
    total = df["importancia"].sum()
    if total > 0:
        df["importancia_relativa"] = df["importancia"] / total
    else:
        df["importancia_relativa"] = 0.0
    return df.sort_values("importancia", ascending=False).reset_index(drop=True)


def save_model(model, path):
    import joblib

    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path
