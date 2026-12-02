# -*- coding: utf-8 -*-
"""Pruebas unitarias del SAD-ERC.

Se ejecutan con:
    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tc_system import config as C  # noqa: E402
from tc_system.data import audit, clean_data, load_raw, split_data  # noqa: E402
from tc_system.fuzzy import FuzzyEngine  # noqa: E402
from tc_system.ga import GeneticSelector  # noqa: E402
from tc_system.preprocessing import build_pipeline, feature_names  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402


class TestDatos(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = load_raw(C.RAW_ARFF)
        cls.clean = clean_data(cls.raw)

    def test_dimensiones(self):
        self.assertEqual(len(self.clean), 400)
        self.assertEqual(len(C.FEATURES), 24)
        self.assertTrue(set(C.FEATURES).issubset(self.clean.columns))

    def test_clases(self):
        self.assertEqual(int((self.clean[C.TARGET] == 1).sum()), 250)
        self.assertEqual(int((self.clean[C.TARGET] == 0).sum()), 150)
        self.assertFalse(self.clean[C.TARGET].isna().any())

    def test_auditoria(self):
        a = audit(self.clean)
        self.assertEqual(a["duplicados"], 0)
        self.assertGreater(a["celdas_faltantes"], 0)
        self.assertGreater(a["variables_con_faltantes"], 0)

    def test_particion_estratificada(self):
        X_train, X_test, y_train, y_test = split_data(self.clean)
        self.assertEqual(len(X_train) + len(X_test), 400)
        self.assertAlmostEqual(y_train.mean(), y_test.mean(), places=1)


class TestPreprocesamiento(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        clean = clean_data(load_raw(C.RAW_ARFF))
        cls.X_train, cls.X_test, cls.y_train, cls.y_test = split_data(clean)
        cls.pipe = build_pipeline(
            LogisticRegression(max_iter=2000, class_weight="balanced"),
        )
        cls.pipe.fit(cls.X_train, cls.y_train)

    def test_sin_nulos_tras_transformar(self):
        Z = self.pipe.named_steps["prep"].transform(self.X_test)
        self.assertFalse(np.isnan(Z).any())

    def test_nombres_de_variables(self):
        names = feature_names(self.pipe)
        self.assertGreaterEqual(len(names), len(C.FEATURES))
        self.assertIn("age", names)

    def test_prediccion_probabilistica(self):
        prob = self.pipe.predict_proba(self.X_test)[:, 1]
        self.assertTrue(np.all((prob >= 0) & (prob <= 1)))


class TestDifuso(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = FuzzyEngine()

    def test_rango_y_categorias(self):
        for p, c, h in [(0, 0.5, 15), (0.5, 1.5, 12), (1, 8, 7)]:
            r = self.engine.evaluate(p, c, h)
            self.assertGreaterEqual(r.prioridad, 0)
            self.assertLessEqual(r.prioridad, 100)
            self.assertIn(r.categoria, {"baja", "media", "alta"})

    def test_monotonia_en_probabilidad(self):
        valores = [
            self.engine.evaluate(p, 2.0, 12.0).prioridad
            for p in (0.05, 0.25, 0.50, 0.75, 0.95)
        ]
        self.assertTrue(all(b >= a - 1e-6 for a, b in zip(valores, valores[1:])))

    def test_alerta_clinica_escala_prioridad(self):
        bajo = self.engine.evaluate(0.10, 1.0, 14.0).prioridad
        alto = self.engine.evaluate(0.10, 5.0, 9.0).prioridad
        self.assertGreater(alto, bajo)

    def test_base_de_reglas_completa(self):
        self.assertEqual(len(self.engine.rule_table), 18)


class TestAlgoritmoGenetico(unittest.TestCase):
    def setUp(self):
        self.ga = GeneticSelector(feature_names=list(C.FEATURES), population_size=6, generations=1)

    def test_cromosoma_no_vacio(self):
        for _ in range(20):
            chrom = self.ga.random_chromosome()
            self.assertEqual(len(chrom), 24)
            self.assertGreaterEqual(chrom.sum(), 1)

    def test_mutacion_no_vacia(self):
        chrom = np.ones(24, dtype=int)
        mutado = self.ga.mutate(chrom)
        self.assertEqual(len(mutado), 24)
        self.assertGreaterEqual(mutado.sum(), 1)

    def test_cruce_conserva_longitud(self):
        a = np.zeros(24, dtype=int)
        b = np.ones(24, dtype=int)
        c1, c2 = self.ga.crossover(a, b)
        self.assertEqual(len(c1), 24)
        self.assertEqual(len(c2), 24)


if __name__ == "__main__":
    unittest.main(verbosity=2)
