# -*- coding: utf-8 -*-
"""Módulo 3: selección de características mediante Algoritmo Genético.

Implementación desde cero (sin DEAP) para dejar explícitos el cromosoma,
la función de aptitud, la selección por torneo, el cruce uniforme, la
mutación por bit-flip y el elitismo. La aptitud es el F1 de la clase ERC
obtenido por validación cruzada estratificada de 5 pliegues, con una
pequeña penalización por parsimonia.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

from . import config as C
from .preprocessing import build_pipeline


@dataclass
class GAResult:
    best_mask: np.ndarray
    best_features: list[str]
    best_fitness: float
    best_cv_f1: float
    history: pd.DataFrame
    feature_frequency: dict[str, float]
    evaluations: int
    cache_hits: int
    elapsed_s: float
    params: dict[str, Any] = field(default_factory=dict)


class GeneticSelector:
    """Selección binaria de variables con un AG generacional elitista."""

    def __init__(
        self,
        feature_names: list[str],
        population_size: int = 24,
        generations: int = 12,
        crossover_rate: float = 0.85,
        mutation_rate: float | None = None,
        tournament_size: int = 3,
        elitism: int = 2,
        parsimony_penalty: float = 0.005,
        random_state: int = C.RANDOM_STATE,
        n_jobs: int = 1,
        estimator_factory: Callable[[], Any] | None = None,
    ):
        self.feature_names = list(feature_names)
        self.n_features = len(self.feature_names)
        self.population_size = population_size
        self.generations = generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = (
            mutation_rate if mutation_rate is not None else 1.0 / self.n_features
        )
        self.tournament_size = tournament_size
        self.elitism = elitism
        self.parsimony_penalty = parsimony_penalty
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.rng = np.random.default_rng(random_state)
        self.estimator_factory = estimator_factory or (
            lambda: RandomForestClassifier(
                n_estimators=110,
                max_depth=8,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=random_state,
                n_jobs=1,
            )
        )
        self.cache: dict[tuple[int, ...], float] = {}
        self.evaluations = 0
        self.cache_hits = 0

    # ------------------------------------------------------------------
    # Cromosoma y aptitud
    # ------------------------------------------------------------------
    def random_chromosome(self, sparsity: float | None = None) -> np.ndarray:
        p = 0.5 if sparsity is None else sparsity
        chrom = (self.rng.random(self.n_features) < p).astype(int)
        if chrom.sum() == 0:
            chrom[self.rng.integers(self.n_features)] = 1
        return chrom

    def _pipeline_for(self, chrom: np.ndarray):
        selected = [f for f, bit in zip(self.feature_names, chrom) if bit]
        numeric = [f for f in selected if f in C.NUMERIC_FEATURES + C.ORDINAL_FEATURES]
        categorical = [f for f in selected if f in C.BINARY_FEATURES]
        from .preprocessing import build_preprocessor

        prep = build_preprocessor(numeric, categorical)
        return build_pipeline(self.estimator_factory(), prep)

    def fitness(self, chrom: np.ndarray, X: pd.DataFrame, y: pd.Series) -> float:
        """F1 medio por CV menos una penalización por parsimonia."""
        key = tuple(int(v) for v in chrom)
        if key in self.cache:
            self.cache_hits += 1
            return self.cache[key]
        if chrom.sum() == 0:
            self.cache[key] = 0.0
            return 0.0

        selected = [f for f, bit in zip(self.feature_names, chrom) if bit]
        pipe = self._pipeline_for(chrom)
        cv = StratifiedKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=self.random_state)
        scores = cross_val_score(
            pipe, X[selected], y, cv=cv, scoring="f1", n_jobs=self.n_jobs,
            error_score="raise",
        )
        f1 = float(np.mean(scores))
        value = f1 - self.parsimony_penalty * (chrom.sum() / self.n_features)
        self.cache[key] = value
        self.evaluations += 1
        return value

    # ------------------------------------------------------------------
    # Operadores genéticos
    # ------------------------------------------------------------------
    def tournament(self, population: list[np.ndarray], fitness: np.ndarray) -> np.ndarray:
        idx = self.rng.integers(0, len(population), size=self.tournament_size)
        winner = idx[np.argmax(fitness[idx])]
        return population[winner].copy()

    def crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.rng.random() >= self.crossover_rate:
            return parent1.copy(), parent2.copy()
        mask = self.rng.random(self.n_features) < 0.5
        child1 = np.where(mask, parent1, parent2)
        child2 = np.where(mask, parent2, parent1)
        return child1.astype(int), child2.astype(int)

    def mutate(self, chrom: np.ndarray) -> np.ndarray:
        flip = self.rng.random(self.n_features) < self.mutation_rate
        child = np.where(flip, 1 - chrom, chrom).astype(int)
        if child.sum() == 0:
            child[self.rng.integers(self.n_features)] = 1
        return child

    def _ensure_non_empty(self, chrom: np.ndarray) -> np.ndarray:
        if chrom.sum() == 0:
            chrom = chrom.copy()
            chrom[self.rng.integers(self.n_features)] = 1
        return chrom

    # ------------------------------------------------------------------
    # Bucle evolutivo
    # ------------------------------------------------------------------
    def run(self, X: pd.DataFrame, y: pd.Series) -> GAResult:
        t0 = time.perf_counter()
        population = [np.ones(self.n_features, dtype=int)]  # incluye el baseline
        population.append(self.random_chromosome(0.75))
        while len(population) < self.population_size:
            population.append(self.random_chromosome(0.45 if len(population) % 2 else 0.30))

        fitness = np.array([self.fitness(c, X, y) for c in population], dtype=float)
        history: list[dict[str, Any]] = []

        def diversity(pop: list[np.ndarray]) -> float:
            if len(pop) < 2:
                return 0.0
            dists = [
                np.mean(pop[i] != pop[j])
                for i in range(len(pop))
                for j in range(i + 1, len(pop))
            ]
            return float(np.mean(dists))

        for gen in range(self.generations):
            order = np.argsort(-fitness)
            history.append({
                "generacion": gen,
                "mejor_fitness": float(fitness[order[0]]),
                "fitness_medio": float(np.mean(fitness)),
                "mejor_n_variables": int(population[order[0]].sum()),
                "diversidad": diversity(population),
                "evaluaciones_acumuladas": self.evaluations,
            })

            new_population = [population[i].copy() for i in order[: self.elitism]]
            while len(new_population) < self.population_size:
                p1 = self.tournament(population, fitness)
                p2 = self.tournament(population, fitness)
                c1, c2 = self.crossover(p1, p2)
                c1 = self._ensure_non_empty(self.mutate(c1))
                c2 = self._ensure_non_empty(self.mutate(c2))
                new_population.extend([c1, c2])
            population = new_population[: self.population_size]
            fitness = np.array([self.fitness(c, X, y) for c in population], dtype=float)

        order = np.argsort(-fitness)
        best = population[order[0]].copy()
        best_f1 = self._cv_f1_only(best, X, y)
        freq = np.mean(np.vstack(population), axis=0)
        history.append({
            "generacion": self.generations,
            "mejor_fitness": float(fitness[order[0]]),
            "fitness_medio": float(np.mean(fitness)),
            "mejor_n_variables": int(population[order[0]].sum()),
            "diversidad": diversity(population),
            "evaluaciones_acumuladas": self.evaluations,
        })
        history_df = pd.DataFrame(history)
        elapsed = time.perf_counter() - t0

        return GAResult(
            best_mask=best,
            best_features=[f for f, b in zip(self.feature_names, best) if b],
            best_fitness=float(fitness[order[0]]),
            best_cv_f1=float(best_f1),
            history=history_df,
            feature_frequency={
                f: float(v) for f, v in zip(self.feature_names, freq)
            },
            evaluations=self.evaluations,
            cache_hits=self.cache_hits,
            elapsed_s=float(elapsed),
            params={
                "poblacion": self.population_size,
                "generaciones": self.generations,
                "tasa_cruce": self.crossover_rate,
                "tasa_mutacion": self.mutation_rate,
                "torneo": self.tournament_size,
                "elitismo": self.elitism,
                "penalizacion": self.parsimony_penalty,
                "aptitud": "F1 (clase ERC) en CV 5 pliegues menos penalización",
            },
        )

    def _cv_f1_only(self, chrom: np.ndarray, X: pd.DataFrame, y: pd.Series) -> float:
        selected = [f for f, bit in zip(self.feature_names, chrom) if bit]
        pipe = self._pipeline_for(chrom)
        cv = StratifiedKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=self.random_state)
        return float(
            np.mean(cross_val_score(pipe, X[selected], y, cv=cv, scoring="f1", n_jobs=self.n_jobs))
        )
