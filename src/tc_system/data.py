# -*- coding: utf-8 -*-
"""Carga, limpieza y auditoría del dataset Chronic Kidney Disease (UCI).

El archivo original está en formato ARFF. Se implementa un lector explícito
para no depender de scipy.io.arff y para poder normalizar etiquetas con
espacios o tabuladores, un problema conocido de esta versión del dataset.
"""
from __future__ import annotations

import csv
import io
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import config as C


# ---------------------------------------------------------------------------
# Lectura del ARFF
# ---------------------------------------------------------------------------
def _parse_attributes(lines: list[str]) -> list[tuple[str, str]]:
    attrs: list[tuple[str, str]] = []
    for line in lines:
        m = re.match(r"@attribute\s+('?[^'\s]+'?)\s+(.+)$", line.strip(), re.I)
        if m:
            name = m.group(1).strip("'").strip()
            kind = m.group(2).strip()
            attrs.append((name, kind))
    return attrs


def load_raw(path: Path | str = C.RAW_ARFF) -> pd.DataFrame:
    """Lee el ARFF y devuelve un DataFrame con los tipos básicos.

    - Los valores ``?`` se convierten en ``NaN``.
    - Se eliminan espacios y tabuladores de todas las celdas de texto.
    - La clase se normaliza a ``ckd`` / ``notckd``.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    attrs: list[tuple[str, str]] = []
    data_start = None
    for i, line in enumerate(lines):
        if line.strip().lower().startswith("@attribute"):
            attrs.extend(_parse_attributes([line]))
        if line.strip().lower() == "@data":
            data_start = i + 1
            break

    if data_start is None or not attrs:
        raise ValueError(f"No se pudo interpretar el ARFF: {path}")

    names = [a[0] for a in attrs]
    rows: list[list[str]] = []
    for raw in lines[data_start:]:
        raw = raw.strip()
        if not raw or raw.startswith("%"):
            continue
        row = next(csv.reader([raw], skipinitialspace=True))
        if len(row) == len(names) + 1:
            # El archivo original contiene tres líneas con una coma extra:
            # dos con coma final y una con un separador vacío intermedio.
            # Se elimina el primer campo vacío para restaurar las 25 columnas.
            for j, value in enumerate(row):
                if value.strip() == "":
                    row.pop(j)
                    break
            else:  # coma final sin campo vacío explícito
                row = row[: len(names)]
        if len(row) != len(names):
            raise ValueError(
                f"Línea con {len(row)} campos (se esperaban {len(names)}): {raw[:120]}"
            )
        rows.append([c.strip().replace("\t", "") for c in row])

    df = pd.DataFrame(rows, columns=names)
    df = df.replace({"?": np.nan, "": np.nan})

    # Tipos numéricos
    for col in C.NUMERIC_FEATURES + C.ORDINAL_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Normalización de textos (las columnas no numéricas del ARFF)
    for col in df.columns:
        if col in C.NUMERIC_FEATURES or col in C.ORDINAL_FEATURES:
            continue
        df[col] = (
            df[col].astype("string")
            .str.strip()
            .str.replace("\t", "", regex=False)
            .str.lower()
        )

    if C.TARGET in df.columns:
        df[C.TARGET] = df[C.TARGET].map(_normalize_target)
        df = df.dropna(subset=[C.TARGET]).copy()
        df[C.TARGET] = df[C.TARGET].astype(int)

    return df.reset_index(drop=True)


def _normalize_target(value: Any) -> float:
    if pd.isna(value):
        return np.nan
    v = str(value).strip().lower().replace("\t", "")
    if v in {"ckd", "1", "yes", "true"}:
        return 1.0
    if v in {"notckd", "not ckd", "0", "no", "false"}:
        return 0.0
    return np.nan


# ---------------------------------------------------------------------------
# Codificación de variables clínicas
# ---------------------------------------------------------------------------
BINARY_MAP = {
    "rbc": {"normal": 1, "abnormal": 0},
    "pc": {"normal": 1, "abnormal": 0},
    "pcc": {"present": 1, "notpresent": 0},
    "ba": {"present": 1, "notpresent": 0},
    "htn": {"yes": 1, "no": 0},
    "dm": {"yes": 1, "no": 0},
    "cad": {"yes": 1, "no": 0},
    "appet": {"good": 1, "poor": 0},
    "pe": {"yes": 1, "no": 0},
    "ane": {"yes": 1, "no": 0},
}


def encode_binary(df: pd.DataFrame) -> pd.DataFrame:
    """Codifica las variables nominales binarias como 0/1.

    Se conserva ``NaN`` para que la imputación se realice dentro del
    pipeline y no contamine el conjunto de prueba.
    """
    out = df.copy()
    for col, mapping in BINARY_MAP.items():
        if col in out.columns:
            out[col] = out[col].map(mapping).astype("float")
    return out


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica codificación y ordena las columnas del dataset."""
    out = encode_binary(df)
    cols = [c for c in C.FEATURES + [C.TARGET] if c in out.columns]
    return out[cols].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Auditoría y partición
# ---------------------------------------------------------------------------
def audit(df: pd.DataFrame) -> dict[str, Any]:
    """Resumen de calidad de datos para el informe."""
    n = len(df)
    missing = df.isna().sum().sort_values(ascending=False)
    missing = missing[missing > 0]
    return {
        "n_pacientes": int(n),
        "n_variables": int(len(C.FEATURES)),
        "n_ckd": int((df[C.TARGET] == 1).sum()),
        "n_no_ckd": int((df[C.TARGET] == 0).sum()),
        "pct_ckd": float((df[C.TARGET] == 1).mean()),
        "duplicados": int(df.duplicated().sum()),
        "celdas_faltantes": int(df.isna().sum().sum()),
        "pct_celdas_faltantes": float(df.isna().mean().mean()),
        "variables_con_faltantes": int((df.isna().sum() > 0).sum()),
        "faltantes_por_variable": {
            k: {"n": int(v), "pct": float(v / n)} for k, v in missing.items()
        },
        "resumen_numerico": {
            col: {
                "min": float(df[col].min()),
                "max": float(df[col].max()),
                "media": float(df[col].mean()),
                "mediana": float(df[col].median()),
                "std": float(df[col].std()),
            }
            for col in C.NUMERIC_FEATURES
            if col in df.columns
        },
    }


def split_data(
    df: pd.DataFrame,
    test_size: float = C.TEST_SIZE,
    random_state: int = C.RANDOM_STATE,
):
    """Partición estratificada entrenamiento/prueba."""
    from sklearn.model_selection import train_test_split

    X = df[C.FEATURES]
    y = df[C.TARGET]
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )


def save_clean(df: pd.DataFrame, path: Path = C.CLEAN_CSV) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")
    return path


if __name__ == "__main__":  # pragma: no cover
    # Ejecución directa: auditoría rápida por consola.
    raw = load_raw()
    clean = clean_data(raw)
    print(clean.head())
    print("\nAuditoría:")
    for k, v in audit(clean).items():
        if k not in {"faltantes_por_variable", "resumen_numerico"}:
            print(f"  {k}: {v}")
