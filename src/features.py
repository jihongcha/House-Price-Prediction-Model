"""Deterministic, row-level features. No target or dataset-wide statistics."""
from __future__ import annotations

import numpy as np
import pandas as pd


def engineer_features(X: pd.DataFrame) -> pd.DataFrame:
    """Build features independently for each house, preserving missing values."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame of predictor columns.")
    if {"Id", "SalePrice"} & set(X.columns):
        raise ValueError("Id and SalePrice must not enter the feature pipeline.")

    out = X.copy()
    if "MSSubClass" in out:
        # Building class is a categorical code rather than a continuous quantity.
        out["MSSubClass"] = out["MSSubClass"].map(
            lambda value: format(float(value), "g") if pd.notna(value) else np.nan
        )

    def total(name: str, columns: list[str], weights: list[float] | None = None) -> None:
        if all(col in out for col in columns):
            values = out[columns]
            if weights is not None:
                values = values.mul(weights, axis=1)
            out[name] = values.sum(axis=1, min_count=len(columns))

    total("TotalSF", ["TotalBsmtSF", "1stFlrSF", "2ndFlrSF"])
    total("TotalBathrooms", ["FullBath", "HalfBath", "BsmtFullBath", "BsmtHalfBath"],
          [1.0, 0.5, 1.0, 0.5])
    total("TotalPorchSF", ["OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch"])

    for name, col in {
        "HasPool": "PoolArea", "Has2ndFloor": "2ndFlrSF", "HasGarage": "GarageArea",
        "HasFireplace": "Fireplaces", "HasBasement": "TotalBsmtSF",
    }.items():
        if col in out:
            out[name] = (out[col] > 0).astype(float).where(out[col].notna())

    for name, col in {"HouseAge": "YearBuilt", "RemodAge": "YearRemodAdd"}.items():
        if "YrSold" in out and col in out:
            out[name] = out["YrSold"] - out[col]

    if {"YrSold", "YearBuilt"} <= set(out.columns):
        observed = out["YrSold"].notna() & out["YearBuilt"].notna()
        out["IsNew"] = (out["YrSold"] == out["YearBuilt"]).astype(float).where(observed)

    if "OverallQual" in out:
        for col in ("TotalSF", "GrLivArea", "GarageArea", "HouseAge"):
            if col in out:
                out["Qual_" + col] = out["OverallQual"] * out[col]

    if "MoSold" in out:
        out["MoSold_sin"] = np.sin(2 * np.pi * out["MoSold"] / 12)
        out["MoSold_cos"] = np.cos(2 * np.pi * out["MoSold"] / 12)

    # Predeclared transforms, not chosen using the complete dataset's skewness.
    for col in ("LotArea", "GrLivArea", "TotalSF", "LotFrontage", "TotalPorchSF"):
        if col in out:
            out["Log_" + col] = np.log1p(out[col].where(out[col] >= 0))

    return out
