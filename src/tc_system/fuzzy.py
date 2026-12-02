# -*- coding: utf-8 -*-
"""Módulo 2: sistema de inferencia difusa para la priorización clínica.

Entradas
--------
- ``prob_ml``: probabilidad de ERC estimada por el modelo supervisado.
- ``creatinina``: creatinina sérica (mg/dL), marcador directo de filtrado.
- ``hemoglobina``: hemoglobina (g/dL), permite detectar anemia asociada.

Salida
------
- ``prioridad`` (0-100): urgencia relativa de evaluación nefrológica.
- ``categoria``: baja / media / alta.
- ``conducta``: recomendación textual para el personal de salud.

El sistema es de tipo Mamdani, con defusificación por centroide. La base de
reglas codifica conocimiento clínico elemental y permite **corregir** al
modelo de ML cuando los marcadores de laboratorio son alarmantes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

try:  # scikit-fuzzy es una dependencia obligatoria del proyecto
    import skfuzzy as fuzz
    from skfuzzy import control as ctrl
except Exception as exc:  # pragma: no cover
    raise ImportError(
        "Se requiere scikit-fuzzy. Instale con: pip install scikit-fuzzy"
    ) from exc

from . import config as C


# ---------------------------------------------------------------------------
# Definición de la base de reglas
# ---------------------------------------------------------------------------
# Cada regla indica la categoría lingüística de cada antecedente y la salida.
# Se listan las 18 combinaciones (3 x 3 x 2) para que la base sea completa.
REGLAS: list[dict[str, str]] = [
    {"prob": "alta", "creat": "muy_alta", "hemo": "baja", "salida": "alta"},
    {"prob": "alta", "creat": "muy_alta", "hemo": "normal", "salida": "alta"},
    {"prob": "alta", "creat": "elevada", "hemo": "baja", "salida": "alta"},
    {"prob": "alta", "creat": "elevada", "hemo": "normal", "salida": "alta"},
    {"prob": "alta", "creat": "normal", "hemo": "baja", "salida": "alta"},
    {"prob": "alta", "creat": "normal", "hemo": "normal", "salida": "media"},
    {"prob": "media", "creat": "muy_alta", "hemo": "baja", "salida": "alta"},
    {"prob": "media", "creat": "muy_alta", "hemo": "normal", "salida": "alta"},
    {"prob": "media", "creat": "elevada", "hemo": "baja", "salida": "alta"},
    {"prob": "media", "creat": "elevada", "hemo": "normal", "salida": "media"},
    {"prob": "media", "creat": "normal", "hemo": "baja", "salida": "media"},
    {"prob": "media", "creat": "normal", "hemo": "normal", "salida": "baja"},
    {"prob": "baja", "creat": "muy_alta", "hemo": "baja", "salida": "alta"},
    {"prob": "baja", "creat": "muy_alta", "hemo": "normal", "salida": "alta"},
    {"prob": "baja", "creat": "elevada", "hemo": "baja", "salida": "media"},
    {"prob": "baja", "creat": "elevada", "hemo": "normal", "salida": "media"},
    {"prob": "baja", "creat": "normal", "hemo": "baja", "salida": "media"},
    {"prob": "baja", "creat": "normal", "hemo": "normal", "salida": "baja"},
]

CONDUCTAS = {
    "baja": (
        "Seguimiento en atención primaria. Repetir creatinina y hemoglobina "
        "en 6 meses y controlar factores de riesgo (hipertensión, diabetes)."
    ),
    "media": (
        "Consulta nefrológica no urgente. Confirmar con laboratorio en 2-4 "
        "semanas e iniciar medidas de protección renal."
    ),
    "alta": (
        "Derivación nefrológica prioritaria. Evaluación en menos de 2 semanas; "
        "considerar ecografía renal y estudio de función renal completo."
    ),
}


def _build_antecedents():
    prob = ctrl.Antecedent(np.arange(0.0, 1.001, 0.001), "prob_ml")
    creat = ctrl.Antecedent(np.arange(0.0, 16.01, 0.01), "creatinina")
    hemo = ctrl.Antecedent(np.arange(3.0, 18.01, 0.01), "hemoglobina")

    # Probabilidad del modelo
    prob["baja"] = fuzz.trimf(prob.universe, [0.0, 0.0, 0.45])
    prob["media"] = fuzz.trimf(prob.universe, [0.25, 0.50, 0.75])
    prob["alta"] = fuzz.trimf(prob.universe, [0.55, 1.0, 1.0])

    # Creatinina sérica (mg/dL)
    creat["normal"] = fuzz.trapmf(creat.universe, [0.0, 0.0, 1.0, 1.3])
    creat["elevada"] = fuzz.trimf(creat.universe, [1.0, 1.9, 3.0])
    creat["muy_alta"] = fuzz.trapmf(creat.universe, [2.4, 3.2, 16.0, 16.0])

    # Hemoglobina (g/dL)
    hemo["baja"] = fuzz.trapmf(hemo.universe, [3.0, 3.0, 11.0, 12.5])
    hemo["normal"] = fuzz.trapmf(hemo.universe, [11.5, 13.0, 18.0, 18.0])
    return prob, creat, hemo


def _build_consequent():
    prioridad = ctrl.Consequent(np.arange(0.0, 100.01, 1.0), "prioridad")
    prioridad["baja"] = fuzz.trapmf(prioridad.universe, [0, 0, 30, 45])
    prioridad["media"] = fuzz.trimf(prioridad.universe, [35, 50, 65])
    prioridad["alta"] = fuzz.trapmf(prioridad.universe, [55, 70, 100, 100])
    return prioridad


@dataclass
class FuzzyResult:
    prioridad: float
    categoria: str
    conducta: str
    activaciones: list[dict[str, Any]]


class FuzzyEngine:
    """Envoltorio de scikit-fuzzy con utilidades de explicación y gráficos."""

    def __init__(self):
        self.prob, self.creat, self.hemo = _build_antecedents()
        self.prioridad = _build_consequent()
        self.rules = self._build_rules()
        self.system = ctrl.ControlSystem(self.rules)
        self.rule_table = REGLAS

    def _build_rules(self):
        rules = []
        terms = {
            "prob_ml": self.prob,
            "creatinina": self.creat,
            "hemoglobina": self.hemo,
        }
        for i, r in enumerate(REGLAS, start=1):
            rule = ctrl.Rule(
                terms["prob_ml"][r["prob"]]
                & terms["creatinina"][r["creat"]]
                & terms["hemoglobina"][r["hemo"]],
                self.prioridad[r["salida"]],
                label=f"R{i}",
            )
            rules.append(rule)
        return rules

    # ------------------------------------------------------------------
    # Evaluación
    # ------------------------------------------------------------------
    def evaluate(self, prob_ml: float, creatinina: float, hemoglobina: float) -> FuzzyResult:
        sim = ctrl.ControlSystemSimulation(self.system)
        sim.input["prob_ml"] = float(np.clip(prob_ml, 0.0, 1.0))
        sim.input["creatinina"] = float(np.clip(creatinina, 0.0, 16.0))
        sim.input["hemoglobina"] = float(np.clip(hemoglobina, 3.0, 18.0))
        sim.compute()
        value = float(np.clip(sim.output["prioridad"], 0.0, 100.0))
        categoria = self.categorize(value)
        return FuzzyResult(
            prioridad=value,
            categoria=categoria,
            conducta=CONDUCTAS[categoria],
            activaciones=self.explain(prob_ml, creatinina, hemoglobina),
        )

    @staticmethod
    def categorize(prioridad: float) -> str:
        if prioridad < 40:
            return "baja"
        if prioridad < 65:
            return "media"
        return "alta"

    def explain(
        self, prob_ml: float, creatinina: float, hemoglobina: float, top: int = 3
    ) -> list[dict[str, Any]]:
        """Aproxima la activación de cada regla (mínimo de membresías).

        scikit-fuzzy no expone directamente los grados de disparo; para la
        explicación textual se recalcula la membresía de cada antecedente.
        """
        mu_prob = {
            t: float(fuzz.interp_membership(self.prob.universe, self.prob[t].mf, prob_ml))
            for t in ("baja", "media", "alta")
        }
        mu_creat = {
            t: float(fuzz.interp_membership(self.creat.universe, self.creat[t].mf, creatinina))
            for t in ("normal", "elevada", "muy_alta")
        }
        mu_hemo = {
            t: float(fuzz.interp_membership(self.hemo.universe, self.hemo[t].mf, hemoglobina))
            for t in ("baja", "normal")
        }

        out = []
        for i, r in enumerate(REGLAS, start=1):
            activation = min(mu_prob[r["prob"]], mu_creat[r["creat"]], mu_hemo[r["hemo"]])
            if activation > 1e-6:
                out.append({
                    "regla": f"R{i}",
                    "activacion": activation,
                    "texto": (
                        f"SI probabilidad={r['prob']} Y creatinina={r['creat']} "
                        f"Y hemoglobina={r['hemo']} ENTONCES prioridad={r['salida']}"
                    ),
                })
        out.sort(key=lambda x: x["activacion"], reverse=True)
        return out[:top]

    def evaluate_frame(self, df) -> np.ndarray:
        """Evalúa un DataFrame con columnas prob_ml, creatinina, hemoglobina."""
        values = []
        for row in df.itertuples(index=False):
            values.append(
                self.evaluate(row.prob_ml, row.creatinina, row.hemoglobina).prioridad
            )
        return np.asarray(values)

    # ------------------------------------------------------------------
    # Visualización
    # ------------------------------------------------------------------
    def plot_memberships(self, path):
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.6))
        specs = [
            (self.prob, "Probabilidad de ERC (modelo ML)", axes[0, 0],
             ["baja", "media", "alta"]),
            (self.creat, "Creatinina sérica (mg/dL)", axes[0, 1],
             ["normal", "elevada", "muy_alta"]),
            (self.hemo, "Hemoglobina (g/dL)", axes[1, 0], ["baja", "normal"]),
            (self.prioridad, "Prioridad de derivación (0-100)", axes[1, 1],
             ["baja", "media", "alta"]),
        ]
        for var, title, ax, terms in specs:
            for term in terms:
                ax.plot(var.universe, var[term].mf, lw=1.8, label=term)
            ax.set_title(title, fontsize=9.5)
            ax.set_ylim(-0.05, 1.08)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7.5, loc="best")
        fig.tight_layout()
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return path

    def plot_surface(self, path):
        import matplotlib.pyplot as plt

        probs = np.linspace(0.0, 1.0, 31)
        creats = np.linspace(0.2, 8.0, 31)
        fig = plt.figure(figsize=(9.2, 3.9))
        for k, hemo_value in enumerate((10.0, 14.0), start=1):
            Z = np.zeros((len(creats), len(probs)))
            sim = ctrl.ControlSystemSimulation(self.system)
            sim.input["hemoglobina"] = hemo_value
            for i, cr in enumerate(creats):
                for j, pr in enumerate(probs):
                    sim.input["prob_ml"] = float(pr)
                    sim.input["creatinina"] = float(cr)
                    sim.compute()
                    Z[i, j] = float(sim.output["prioridad"])
            ax = fig.add_subplot(1, 2, k, projection="3d")
            P, Cg = np.meshgrid(probs, creats)
            ax.plot_surface(P, Cg, Z, cmap="viridis", linewidth=0, antialiased=True, alpha=0.92)
            ax.set_xlabel("Probabilidad ML", fontsize=8)
            ax.set_ylabel("Creatinina (mg/dL)", fontsize=8)
            ax.set_zlabel("Prioridad", fontsize=8)
            ax.set_title(f"Hemoglobina = {hemo_value:.0f} g/dL", fontsize=9)
            ax.view_init(elev=24, azim=-128)
            ax.tick_params(labelsize=7)
        fig.tight_layout()
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return path


if __name__ == "__main__":  # pragma: no cover
    engine = FuzzyEngine()
    for p, c, h in [(0.9, 5.0, 9.0), (0.8, 1.0, 13.0), (0.1, 4.0, 10.0), (0.1, 1.0, 14.0)]:
        r = engine.evaluate(p, c, h)
        print(f"p={p} creat={c} hemo={h} -> {r.prioridad:.1f} ({r.categoria})")
