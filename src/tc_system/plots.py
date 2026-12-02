# -*- coding: utf-8 -*-
"""Figuras del informe y de la defensa.

Todas las funciones guardan PNG a 300 dpi con fondo blanco y una paleta
consistente (azul marino, verde azulado y cobre) para el informe.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter

from . import config as C

NAVY = "#12324a"
TEAL = "#1f6f6b"
COPPER = "#b06a3b"
GRAY = "#5d6b78"
LIGHT = "#d7e0e7"
RED = "#a63a3a"
GREEN = "#2e7d5b"

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.family": "DejaVu Sans",
    "font.size": 8.6,
    "axes.titlesize": 9.4,
    "axes.labelsize": 8.6,
    "axes.edgecolor": "#8a9aa8",
    "axes.linewidth": 0.7,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.4,
    "figure.facecolor": "white",
})


def _save(fig, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _comma(x, pos=None):
    return f"{x:.2f}".replace(".", ",")


# ---------------------------------------------------------------------------
# EDA
# ---------------------------------------------------------------------------
def plot_eda(df: pd.DataFrame, audit: dict[str, Any], path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.4))
    counts = [audit["n_no_ckd"], audit["n_ckd"]]
    bars = axes[0].bar(["No ERC", "ERC"], counts, color=[TEAL, COPPER], width=0.55)
    for b, v in zip(bars, counts):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 6, f"{v}\n({v/sum(counts):.1%})",
                     ha="center", va="bottom", fontsize=8)
    axes[0].set_ylim(0, max(counts) * 1.28)
    axes[0].set_ylabel("Pacientes")
    axes[0].set_title("(a) Distribución de la clase")
    axes[0].grid(axis="y", alpha=0.25)

    miss = audit["faltantes_por_variable"]
    top = sorted(miss.items(), key=lambda kv: kv[1]["pct"], reverse=True)[:12]
    labels = [C.FEATURE_LABELS.get(k, k) for k, _ in top][::-1]
    values = [v["pct"] * 100 for _, v in top][::-1]
    axes[1].barh(labels, values, color=NAVY, alpha=0.82)
    for i, v in enumerate(values):
        axes[1].text(v + 0.6, i, f"{v:.1f}%", va="center", fontsize=7)
    axes[1].set_xlabel("Valores faltantes (%)")
    axes[1].set_title("(b) Faltantes por variable (top 12)")
    axes[1].set_xlim(0, max(values) * 1.18)
    axes[1].grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return _save(fig, path)


def plot_clinico(df: pd.DataFrame, path: Path):
    import seaborn as sns

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.3))
    tmp = df.copy()
    tmp["Clase"] = tmp[C.TARGET].map({1: "ERC", 0: "No ERC"})
    for ax, col, title in [
        (axes[0], "sc", "(a) Creatinina sérica"),
        (axes[1], "hemo", "(b) Hemoglobina"),
    ]:
        sns.kdeplot(
            data=tmp, x=col, hue="Clase", fill=True, common_norm=False,
            palette={"ERC": COPPER, "No ERC": TEAL}, alpha=0.35, ax=ax,
            linewidth=1.2, warn_singular=False,
        )
        ax.set_title(title)
        ax.set_xlabel(C.FEATURE_LABELS[col])
        ax.set_ylabel("Densidad")
        ax.grid(alpha=0.22)
    fig.tight_layout()
    return _save(fig, path)


# ---------------------------------------------------------------------------
# Arquitectura
# ---------------------------------------------------------------------------
def _box(ax, x, y, w, h, title, body, color, text_color="white"):
    box = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=0.8, edgecolor=color, facecolor=color, alpha=0.96,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h - 0.035, title, ha="center", va="top",
            fontsize=8.2, fontweight="bold", color=text_color)
    ax.text(x + w / 2, y + h - 0.085, body, ha="center", va="top",
            fontsize=6.9, color=text_color, linespacing=1.25)


def _arrow(ax, x1, y1, x2, y2, color=GRAY, style="-|>", lw=1.2, connectionstyle="arc3,rad=0"):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle=style, mutation_scale=9,
        linewidth=lw, color=color, connectionstyle=connectionstyle,
    ))


def plot_arquitectura(path: Path):
    fig, ax = plt.subplots(figsize=(9.6, 4.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")

    # Entrada
    _box(ax, 0.15, 3.05, 1.55, 1.25, "Datos UCI", "400 pacientes\n24 variables\nvalores faltantes", NAVY)
    # Preprocesamiento
    _box(ax, 2.05, 3.05, 1.75, 1.25, "Preprocesamiento", "imputación\nwinsorización\nescalado", "#2b5f7a")
    # GA
    _box(ax, 4.15, 3.55, 1.75, 1.15, "Módulo 3 · AG", "selección de\nvariables (F1)", TEAL)
    # ML
    _box(ax, 4.15, 1.95, 1.75, 1.18, "Módulo 1 · ML", "LogReg · SVM\nRandom Forest", "#2b5f7a")
    # Difuso
    _box(ax, 6.35, 2.65, 1.85, 1.55, "Módulo 2 · Difuso", "probabilidad +\ncreatinina +\nhemoglobina", COPPER)
    # Salida
    _box(ax, 8.55, 2.75, 1.3, 1.35, "Decisión", "prioridad\nconducta\nalertas", GREEN)

    _arrow(ax, 1.70, 3.67, 2.05, 3.67)
    _arrow(ax, 3.80, 3.67, 4.15, 4.08, color=TEAL)
    _arrow(ax, 4.15, 4.08, 3.80, 3.67, color=TEAL, lw=0.8, connectionstyle="arc3,rad=0.15")
    _arrow(ax, 3.80, 3.30, 4.15, 2.55)
    _arrow(ax, 5.02, 3.50, 5.02, 3.13, color=TEAL)
    _arrow(ax, 5.90, 2.55, 6.35, 3.05)
    _arrow(ax, 8.20, 3.42, 8.55, 3.42)

    ax.text(5.02, 1.55, "probabilidad de ERC", ha="center", fontsize=7.2, color=GRAY)
    ax.text(5.02, 0.85, "El AG optimiza el subconjunto de variables que alimenta al modelo;\n"
                        "el modelo entrega la probabilidad y el módulo difuso la convierte\n"
                        "en una recomendación clínica explicable.",
            ha="center", fontsize=7.4, color=NAVY, linespacing=1.35)
    ax.text(4.15, 4.88, "Módulos del sistema integrado", fontsize=10.2,
            fontweight="bold", color=NAVY)
    return _save(fig, path)


# ---------------------------------------------------------------------------
# Resultados de clasificación
# ---------------------------------------------------------------------------
def plot_model_comparison(results: dict[str, Any], path: Path):
    names = [k for k in results if not k.startswith("_")]
    metrics = [("f1", "F1 ERC"), ("recall", "Recall ERC"), ("roc_auc", "AUC")]
    x = np.arange(len(names))
    width = 0.26
    colors = [NAVY, TEAL, COPPER]
    fig, ax = plt.subplots(figsize=(8.8, 3.5))
    for i, (key, label) in enumerate(metrics):
        means = [results[n]["cv"][key]["media"] for n in names]
        stds = [results[n]["cv"][key]["std"] for n in names]
        ax.bar(x + (i - 1) * width, means, width, yerr=stds, capsize=2.5,
               label=label, color=colors[i], alpha=0.9, error_kw={"lw": 0.7})
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0.55, 1.02)
    ax.set_ylabel("Valor medio (CV 5×3)")
    ax.set_title("Comparación de modelos supervisados")
    ax.legend(ncol=3, loc="lower center", frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return _save(fig, path)


def plot_roc_pr(y_true, probs: dict[str, np.ndarray], path: Path):
    from sklearn.metrics import auc, precision_recall_curve, roc_curve

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5))
    colors = {"Regresión logística": NAVY, "SVM (RBF)": TEAL, "Random Forest": COPPER}
    for name, p in probs.items():
        fpr, tpr, _ = roc_curve(y_true, p)
        axes[0].plot(fpr, tpr, lw=1.6, label=f"{name} (AUC={auc(fpr, tpr):.3f})",
                     color=colors.get(name, GRAY))
        prec, rec, _ = precision_recall_curve(y_true, p)
        axes[1].plot(rec, prec, lw=1.6, label=name, color=colors.get(name, GRAY))
    axes[0].plot([0, 1], [0, 1], "--", color=GRAY, lw=0.8)
    axes[0].set_xlabel("Tasa de falsos positivos")
    axes[0].set_ylabel("Tasa de verdaderos positivos")
    axes[0].set_title("(a) Curva ROC")
    axes[0].legend(loc="lower right", frameon=False)
    axes[0].grid(alpha=0.22)
    axes[1].set_xlabel("Recall (ERC)")
    axes[1].set_ylabel("Precisión (ERC)")
    axes[1].set_title("(b) Curva precisión-recall")
    axes[1].legend(loc="lower left", frameon=False)
    axes[1].grid(alpha=0.22)
    fig.tight_layout()
    return _save(fig, path)


def plot_confusion(y_true, probs: dict[str, np.ndarray], path: Path, threshold=0.5):
    from sklearn.metrics import confusion_matrix

    names = list(probs)
    fig, axes = plt.subplots(1, len(names), figsize=(4.5 * len(names), 3.5))
    if len(names) == 1:
        axes = [axes]
    for ax, name in zip(axes, names):
        pred = (probs[name] >= threshold).astype(int)
        cm = confusion_matrix(y_true, pred, labels=[0, 1])
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.15)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=12,
                        color="white" if cm[i, j] > cm.max() * 0.55 else NAVY,
                        fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["No ERC", "ERC"])
        ax.set_yticklabels(["No ERC", "ERC"])
        ax.set_xlabel("Predicción")
        ax.set_ylabel("Real")
        ax.set_title(name)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(False)
    fig.tight_layout()
    return _save(fig, path)


def plot_feature_importance(df: pd.DataFrame, path: Path, top: int = 15):
    data = df.head(top).iloc[::-1]
    labels = [C.FEATURE_LABELS.get(v, v) for v in data["variable"]]
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    ax.barh(labels, data["importancia_relativa"], color=TEAL, alpha=0.88)
    ax.set_xlabel("Importancia relativa")
    ax.set_title("Variables más relevantes del modelo final")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return _save(fig, path)


# ---------------------------------------------------------------------------
# Algoritmo genético
# ---------------------------------------------------------------------------
def plot_ga(ga, path: Path):
    hist = ga.history
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5))
    axes[0].plot(hist["generacion"], hist["mejor_fitness"], marker="o", ms=3,
                 color=COPPER, label="Mejor")
    axes[0].plot(hist["generacion"], hist["fitness_medio"], marker="s", ms=2.5,
                 color=NAVY, label="Media")
    axes[0].set_xlabel("Generación")
    axes[0].set_ylabel("Aptitud (F1 – penalización)")
    axes[0].set_title("(a) Convergencia del AG")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.25)

    freq = pd.Series(ga.feature_frequency).sort_values(ascending=False).head(15)[::-1]
    labels = [C.FEATURE_LABELS.get(k, k) for k in freq.index]
    axes[1].barh(labels, freq.values * 100, color=TEAL, alpha=0.88)
    axes[1].set_xlabel("Frecuencia en la población final (%)")
    axes[1].set_title("(b) Variables más seleccionadas")
    axes[1].grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return _save(fig, path)


# ---------------------------------------------------------------------------
# Integración
# ---------------------------------------------------------------------------
def plot_decisions(cases: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(8.4, 3.9))
    colors = {"baja": TEAL, "media": COPPER, "alta": RED}
    for cat in ("baja", "media", "alta"):
        sub = cases[cases["categoria"] == cat]
        ax.scatter(sub["probabilidad_ml"], sub["prioridad"], s=42,
                   color=colors[cat], label=f"Prioridad {cat}", edgecolor="white", linewidth=0.6, zorder=3)
    ax.axvspan(0.40, 0.60, color=GRAY, alpha=0.12, zorder=0)
    ax.axvline(0.5, color=GRAY, ls="--", lw=0.9)
    ax.text(0.505, 2, "umbral ML", fontsize=7, color=GRAY)
    ax.text(0.405, 96, "zona gris", fontsize=7, color=GRAY)
    for _, row in cases.iterrows():
        marker = "o" if row["real"] == 1 else "x"
        ax.scatter(row["probabilidad_ml"], row["prioridad"], marker=marker,
                   s=70 if marker == "x" else 0.1, color=NAVY, zorder=4)
    ax.set_xlabel("Probabilidad de ERC estimada por el modelo")
    ax.set_ylabel("Prioridad difusa (0-100)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 100)
    ax.set_title("Decisiones finales sobre casos representativos")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.22)
    fig.tight_layout()
    return _save(fig, path)
