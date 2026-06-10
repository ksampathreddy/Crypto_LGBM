"""ML filter for live strategy gates — LightGBM regressor predicting net_R.

Ported from back-test/ml/standalone_filter.py. Trimmed to LightGBM-only for
v1 (CatBoost can be added later). The trained model is paired with a
sidecar JSON describing its feature schema:

    lgb_2026H1.txt           ← LightGBM Booster
    lgb_2026H1_meta.json     ← { feature_cols, categorical_cols, categories }

At signal time the live strategy builds a feature dict, passes to score(),
and skips signals where pred < threshold.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class MLFilter:
    """Loaded LightGBM Booster + its training-time metadata."""
    model: Any                    # lgb.Booster
    feature_cols: list[str]
    categorical_cols: list[str]
    categories: dict[str, list]
    extras: dict


def load_filter(model_path: str | Path) -> MLFilter:
    """Load a LightGBM model + sidecar meta JSON."""
    import lightgbm as lgb

    path = Path(model_path)
    meta_path = path.with_name(path.stem + "_meta.json")
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Model metadata not found: {meta_path}")
    meta = json.loads(meta_path.read_text())

    if path.suffix != ".txt":
        raise ValueError(
            f"Only LightGBM .txt models supported in live (got {path.suffix}). "
            f"Use back-test repo for CatBoost/ensemble experimentation."
        )

    booster = lgb.Booster(model_file=str(path))
    return MLFilter(
        model=booster,
        feature_cols=list(meta["feature_cols"]),
        categorical_cols=list(meta["categorical_cols"]),
        categories=dict(meta["categories"]),
        extras={k: v for k, v in meta.items()
                if k not in ("feature_cols", "categorical_cols", "categories")},
    )


def score(f: MLFilter, feat: dict) -> float:
    """Score one signal — feature dict in, predicted net_R out.

    Categoricals get integer-encoded via training-time `cats.index()`. Unseen
    categorical values become NaN (LightGBM handles NaN natively). Missing
    numerics also become NaN.
    """
    row: dict[str, Any] = {}
    for c in f.feature_cols:
        v = feat.get(c, float("nan"))
        if c in f.categorical_cols:
            cats = f.categories.get(c, [])
            if v is None or (isinstance(v, float) and v != v):
                row[c] = float("nan")
            else:
                s = str(v)
                try:
                    row[c] = float(cats.index(s))
                except ValueError:
                    row[c] = float("nan")
        else:
            row[c] = (
                float(v) if v is not None and not (isinstance(v, float) and v != v)
                else float("nan")
            )

    X = pd.DataFrame([row], columns=f.feature_cols)
    return float(f.model.predict(X)[0])
