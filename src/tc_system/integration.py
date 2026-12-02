# -*- coding: utf-8 -*-
"""Integración de los tres módulos en un único sistema de apoyo a la decisión.

Flujo:
    datos del paciente -> preprocesamiento -> modelo (probabilidad)
    -> motor difuso (probabilidad + creatinina + hemoglobina)
    -> prioridad, categoría y conducta recomendada.

El sistema es deliberadamente conservador: si el modelo y los marcadores de
laboratorio discrepan, la capa difusa puede **escalar** la prioridad. Además,
marca explícitamente la "zona gris" (probabilidad cercana a 0,5) para que la
decisión no se presente como más segura de lo que es.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from . import config as C
from .fuzzy import FuzzyEngine, FuzzyResult


@dataclass
class Decision:
    probabilidad_ml: float
    prediccion_ml: int
    prioridad: float
    categoria: str
    conducta: str
    confianza: float
    zona_gris: bool
    alerta_clinica: list[str] = field(default_factory=list)
    explicacion: str = ""
    activaciones: list[dict[str, Any]] = field(default_factory=list)
    creatinina: float = float("nan")
    hemoglobina: float = float("nan")

    def to_dict(self) -> dict[str, Any]:
        return {
            "probabilidad_ml": round(self.probabilidad_ml, 4),
            "prediccion_ml": self.prediccion_ml,
            "prioridad": round(self.prioridad, 2),
            "categoria": self.categoria,
            "conducta": self.conducta,
            "confianza": round(self.confianza, 4),
            "zona_gris": self.zona_gris,
            "alerta_clinica": self.alerta_clinica,
            "explicacion": self.explicacion,
            "creatinina": None if np.isnan(self.creatinina) else round(self.creatinina, 2),
            "hemoglobina": None if np.isnan(self.hemoglobina) else round(self.hemoglobina, 2),
        }


class DecisionSupportSystem:
    """Orquesta el modelo supervisado y el motor de inferencia difusa."""

    def __init__(
        self,
        pipeline,
        fuzzy: FuzzyEngine | None = None,
        threshold: float = C.UMBRAL_PROBABILIDAD,
        reference: dict[str, float] | None = None,
        features: list[str] | None = None,
    ):
        self.pipeline = pipeline
        self.fuzzy = fuzzy or FuzzyEngine()
        self.threshold = threshold
        self.reference = reference or {}
        self.features = list(features or C.FEATURES)

    def _reference_value(self, key: str, default: float) -> float:
        value = self.reference.get(key, default)
        return float(value) if value is not None and not pd.isna(value) else default

    def decide(self, paciente: dict[str, Any] | pd.Series) -> Decision:
        if isinstance(paciente, pd.Series):
            data = paciente.to_dict()
        else:
            data = dict(paciente)
        row = pd.DataFrame([{f: data.get(f, np.nan) for f in C.FEATURES}])

        prob = float(self.pipeline.predict_proba(row[self.features])[0, 1])
        pred = int(prob >= self.threshold)

        creat = data.get("sc", np.nan)
        hemo = data.get("hemo", np.nan)
        creat = float(creat) if creat is not None and not pd.isna(creat) else self._reference_value("sc", 1.2)
        hemo = float(hemo) if hemo is not None and not pd.isna(hemo) else self._reference_value("hemo", 12.0)

        fr: FuzzyResult = self.fuzzy.evaluate(prob, creat, hemo)

        alertas = []
        if creat >= C.UMBRAL_CREATININA_ALTA:
            alertas.append(
                f"Creatinina {creat:.2f} mg/dL por encima del umbral "
                f"({C.UMBRAL_CREATININA_ALTA:.2f} mg/dL)."
            )
        if hemo < C.UMBRAL_HEMOGLOBINA_BAJA:
            alertas.append(
                f"Hemoglobina {hemo:.1f} g/dL por debajo del umbral "
                f"({C.UMBRAL_HEMOGLOBINA_BAJA:.1f} g/dL)."
            )

        confianza = max(prob, 1.0 - prob)
        zona_gris = 0.40 <= prob <= 0.60

        conducta = fr.conducta
        if zona_gris:
            conducta += (
                " Zona gris del modelo: se recomienda repetir la analítica y "
                "valorar el juicio clínico antes de descartar ERC."
            )

        regla_txt = fr.activaciones[0]["texto"] if fr.activaciones else "sin regla dominante"
        explicacion = (
            f"El modelo estima una probabilidad de ERC de {prob:.2%}. "
            f"Con creatinina de {creat:.2f} mg/dL y hemoglobina de {hemo:.1f} g/dL, "
            f"la regla dominante es: {regla_txt.lower()} "
            f"La prioridad resultante es {fr.prioridad:.1f}/100 ({fr.categoria})."
        )

        return Decision(
            probabilidad_ml=prob,
            prediccion_ml=pred,
            prioridad=fr.prioridad,
            categoria=fr.categoria,
            conducta=conducta,
            confianza=confianza,
            zona_gris=zona_gris,
            alerta_clinica=alertas,
            explicacion=explicacion,
            activaciones=fr.activaciones,
            creatinina=creat,
            hemoglobina=hemo,
        )

    def decide_batch(self, X: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for _, paciente in X.iterrows():
            d = self.decide(paciente).to_dict()
            rows.append(d)
        return pd.DataFrame(rows, index=X.index)

    # ------------------------------------------------------------------
    # Demostración y análisis de la integración
    # ------------------------------------------------------------------
    def casos_demostracion(
        self, X_test: pd.DataFrame, y_test: pd.Series, max_casos: int = 8
    ) -> pd.DataFrame:
        """Selecciona casos clínicamente ilustrativos del conjunto de prueba.

        El objetivo es cubrir el espacio de decisión, no lucir el modelo: se
        incluyen aciertos claros, errores (si existen), el paciente más cercano
        al umbral, el de mayor alteración de laboratorio y el más incompleto.
        """
        probs = self.pipeline.predict_proba(X_test[self.features])[:, 1]
        base = X_test.copy()
        base["_prob"] = probs
        base["_real"] = y_test.values
        base["_dist_050"] = np.abs(probs - 0.5)
        base["_faltantes"] = X_test.isna().sum(axis=1).values

        candidatos: list[int] = []

        def add(idx):
            if idx is not None and idx not in candidatos:
                candidatos.append(int(idx))

        add(base.sort_values("_prob", ascending=False).index[0])      # ERC más evidente
        add(base.sort_values("_prob").index[0])                       # sano más evidente
        add(base.sort_values("_dist_050").index[0])                   # caso límite
        add(base.sort_values("sc", ascending=False).index[0])         # peor función renal
        add(base.sort_values("hemo").index[0])                        # anemia más severa
        add(base.sort_values("_faltantes", ascending=False).index[0])  # más incompleto
        tp = base[base["_real"] == 1].sort_values("_prob", ascending=False)
        add(tp.index[-1] if len(tp) else None)                        # positivo menos claro
        tn = base[base["_real"] == 0].sort_values("_prob")
        add(tn.index[-1] if len(tn) else None)                        # negativo menos claro
        fn = base[(base["_real"] == 1) & (base["_prob"] < 0.5)].sort_values("_prob")
        add(fn.index[0] if len(fn) else None)                         # falso negativo
        fp = base[(base["_real"] == 0) & (base["_prob"] >= 0.5)].sort_values(
            "_prob", ascending=False
        )
        add(fp.index[0] if len(fp) else None)                         # falso positivo

        casos = base.loc[candidatos[:max_casos]]
        out = self.decide_batch(casos[C.FEATURES])
        out.insert(0, "paciente", casos.index)
        out.insert(1, "real", casos["_real"].astype(int).values)
        out["creatinina"] = casos["sc"].values
        out["hemoglobina"] = casos["hemo"].values
        out["edad"] = casos["age"].values
        return out.reset_index(drop=True)

    # ------------------------------------------------------------------
    # Auditoría contrafactual del módulo de conocimiento
    # ------------------------------------------------------------------
    ESCENARIOS: list[dict[str, Any]] = [
        {
            "escenario": "ERC avanzada evidente",
            "prob_ml": 0.93, "sc": 4.2, "hemo": 9.4, "esperado": "alta",
            "lectura": "Coinciden modelo y laboratorio: derivación prioritaria.",
        },
        {
            "escenario": "Modelo subestima, laboratorio alerta",
            "prob_ml": 0.08, "sc": 5.1, "hemo": 8.8, "esperado": "alta",
            "lectura": "El conocimiento clínico corrige un falso negativo del modelo.",
        },
        {
            "escenario": "Modelo alarmado, laboratorio normal",
            "prob_ml": 0.94, "sc": 0.9, "hemo": 14.1, "esperado": "media",
            "lectura": "No se deriva de urgencia sin confirmación: posible falso positivo.",
        },
        {
            "escenario": "Zona gris con creatinina límite",
            "prob_ml": 0.50, "sc": 1.5, "hemo": 12.6, "esperado": "media",
            "lectura": "La incertidumbre se comunica y se pide confirmación.",
        },
        {
            "escenario": "Anemia sin azoados elevados",
            "prob_ml": 0.32, "sc": 0.9, "hemo": 9.6, "esperado": "media",
            "lectura": "La hemoglobina baja eleva la prioridad aunque el modelo dude.",
        },
        {
            "escenario": "Paciente sin hallazgos",
            "prob_ml": 0.03, "sc": 0.8, "hemo": 14.8, "esperado": "baja",
            "lectura": "Seguimiento en atención primaria, sin sobrecargar nefrología.",
        },
    ]

    def escenarios_estres(self) -> pd.DataFrame:
        """Evalúa el módulo difuso sobre escenarios clínicos diseñados.

        No son pacientes reales: son pruebas de caja blanca del conocimiento
        codificado. Sirven para verificar que la capa difusa responde como se
        espera incluso cuando el modelo se equivoca.
        """
        rows = []
        for e in self.ESCENARIOS:
            d = self.fuzzy.evaluate(e["prob_ml"], e["sc"], e["hemo"])
            rows.append({
                "escenario": e["escenario"],
                "prob_ml": e["prob_ml"],
                "creatinina": e["sc"],
                "hemoglobina": e["hemo"],
                "prioridad": d.prioridad,
                "categoria": d.categoria,
                "categoria_esperada": e["esperado"],
                "cumple": d.categoria == e["esperado"],
                "conducta": d.conducta,
                "lectura": e["lectura"],
            })
        return pd.DataFrame(rows)

    def resumen_integracion(self, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, Any]:
        from scipy.stats import spearmanr
        from sklearn.metrics import roc_auc_score

        probs = self.pipeline.predict_proba(X_test[self.features])[:, 1]
        decisions = self.decide_batch(X_test)
        pred = (probs >= self.threshold).astype(int)
        cat = decisions["categoria"].values
        prioridad = decisions["prioridad"].values

        # Escalamientos: el ML dice negativo pero la capa difusa prioriza alto
        escalados = (pred == 0) & (cat == "alta")
        escalados_media = (pred == 0) & (cat == "media")
        # Moderaciones: el ML dice positivo pero la capa difusa queda baja
        moderados = (pred == 1) & (cat == "baja")
        fn_ml = (pred == 0) & (y_test.values == 1)

        rho, _ = spearmanr(probs, prioridad)
        return {
            "n": int(len(X_test)),
            "conteo_categorias": {
                k: int((cat == k).sum()) for k in ("baja", "media", "alta")
            },
            "prioridad_media_por_clase": {
                "ERC": float(decisions.loc[y_test.values == 1, "prioridad"].mean()),
                "No ERC": float(decisions.loc[y_test.values == 0, "prioridad"].mean()),
            },
            "auc_prioridad": float(roc_auc_score(y_test, prioridad)),
            "auc_ml": float(roc_auc_score(y_test, probs)),
            "spearman_prob_prioridad": float(rho),
            "fn_ml": int(fn_ml.sum()),
            "escalamientos_ml_negativo": int(escalados.sum()),
            "escalamientos_ml_negativo_a_media": int(escalados_media.sum()),
            "escalamientos_ml_negativo_total": int((escalados | escalados_media).sum()),
            "escalamientos_ml_negativo_total_erc": int(
                (fn_ml & (escalados | escalados_media)).sum()
            ),
            "escalamientos_verdaderos_erc": int(((y_test.values == 1) & escalados).sum()),
            "moderaciones_ml_positivo": int(moderados.sum()),
            "moderaciones_falsos_positivos": int(((y_test.values == 0) & moderados).sum()),
            "zona_gris": int(decisions["zona_gris"].sum()),
            "confianza_media": float(decisions["confianza"].mean()),
            "coincidencia_categoria_alta_con_ml": float(
                ((cat == "alta") == (pred == 1)).mean()
            ),
        }


def reference_from_training(X_train: pd.DataFrame) -> dict[str, float]:
    """Medianas de las variables usadas por el módulo difuso."""
    return {
        "sc": float(np.nanmedian(X_train["sc"])),
        "hemo": float(np.nanmedian(X_train["hemo"])),
    }
