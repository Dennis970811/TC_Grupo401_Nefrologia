# -*- coding: utf-8 -*-
"""Preprocesamiento reproducible para el pipeline de ERC.

El diseño evita fuga de información: la imputación, el recorte de valores
extremos y el escalado se ajustan **solo** con el pliegue o el conjunto de
entrenamiento correspondiente.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.utils.validation import check_array, check_is_fitted

from . import config as C


class Winsorizer(BaseEstimator, TransformerMixin):
    """Recorta valores extremos a los cuantiles aprendidos.

    Se aplica después de imputar y antes de escalar. El objetivo es reducir
    el efecto de valores atípicos clínicos extremos (p. ej., creatinina muy
    alta) sin eliminar pacientes del dataset, algo importante en salud.
    """

    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):  # noqa: D401
        X = check_array(X, dtype=float)
        self.lower_ = np.quantile(X, self.lower, axis=0)
        self.upper_ = np.quantile(X, self.upper, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "lower_")
        X = check_array(X, dtype=float)
        return np.clip(X, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "n_features_in_")
        if input_features is None:
            return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
        return np.asarray(input_features, dtype=object)


def build_preprocessor(
    numeric_features: Iterable[str] | None = None,
    categorical_features: Iterable[str] | None = None,
) -> ColumnTransformer:
    """Construye el ColumnTransformer del sistema.

    - Numéricas: imputación por mediana + indicador de faltante, recorte de
      outliers (1-99 %) y estandarización.
    - Categóricas binarias: imputación por moda, codificación ordinal 0/1 y
      estandarización.
    """
    numeric_features = list(numeric_features or C.NUMERIC_FEATURES + C.ORDINAL_FEATURES)
    categorical_features = list(categorical_features or C.BINARY_FEATURES)

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("winsor", Winsorizer(0.01, 0.99)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    dtype=float,
                ),
            ),
            ("scaler", StandardScaler()),
        ]
    )

    transformers = []
    if numeric_features:
        transformers.append(("num", numeric_pipe, numeric_features))
    if categorical_features:
        transformers.append(("cat", categorical_pipe, categorical_features))

    if not transformers:
        raise ValueError("Se debe seleccionar al menos una variable.")

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_pipeline(model, preprocessor: ColumnTransformer | None = None) -> Pipeline:
    """Une el preprocesamiento con un estimador de scikit-learn."""
    return Pipeline(
        steps=[
            ("prep", preprocessor if preprocessor is not None else build_preprocessor()),
            ("model", clone(model)),
        ]
    )


def feature_names(pipeline: Pipeline) -> list[str]:
    """Nombres de las variables después del preprocesamiento."""
    prep = pipeline.named_steps["prep"]
    names = list(prep.get_feature_names_out())
    return [str(n).replace("num__", "").replace("cat__", "") for n in names]


def transform_to_frame(pipeline: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Devuelve la matriz transformada con nombres de columna legibles."""
    prep = pipeline.named_steps["prep"]
    Z = prep.transform(X)
    return pd.DataFrame(Z, columns=feature_names(pipeline), index=X.index)


if __name__ == "__main__":  # pragma: no cover
    from .data import clean_data, load_raw, split_data

    df = clean_data(load_raw())
    X_train, X_test, y_train, y_test = split_data(df)
    pipe = build_pipeline(
        __import__("sklearn.linear_model", fromlist=["LogisticRegression"]).LogisticRegression()
    )
    pipe.fit(X_train, y_train)
    print("Variables transformadas:", len(feature_names(pipe)))
    print(transform_to_frame(pipe, X_test.head()).round(2).to_string())
