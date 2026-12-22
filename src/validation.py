"""Outer-fold evaluation; optional stacking weights are fit on inner OOF only."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from .models import make_pipeline


def log_rmse(y: np.ndarray, predictions: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    if y.shape != predictions.shape or not np.isfinite(y).all() or not np.isfinite(predictions).all():
        raise ValueError("Targets and predictions must be finite arrays of identical shape.")
    return float(np.sqrt(np.mean(np.square(y - predictions))))


def clean_log_predictions(predictions: np.ndarray) -> np.ndarray:
    result = np.asarray(predictions, dtype=float).reshape(-1)
    if not np.isfinite(result).all():
        raise ValueError("Model returned a nonfinite prediction.")
    # Ensure the inverse log1p transform produces nonnegative prices.
    return np.maximum(result, 0.0)


def fit_blend_weights(predictions: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, str]:
    """Minimize log-scale MSE subject to nonnegative weights summing to one."""
    p = np.asarray(predictions, dtype=float)
    target = np.asarray(y, dtype=float)
    if p.ndim != 2 or p.shape[0] != len(target) or p.shape[1] == 0:
        raise ValueError("Invalid blend matrix or target shape.")
    if not np.isfinite(p).all() or not np.isfinite(target).all():
        raise ValueError("Blend inputs must be finite.")
    initial = np.full(p.shape[1], 1.0 / p.shape[1])
    if p.shape[1] == 1:
        return initial, "single_model"
    result = minimize(
        lambda w: float(np.mean((p @ w - target) ** 2)),
        initial,
        jac=lambda w: 2 * p.T @ (p @ w - target) / len(target),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * p.shape[1],
        constraints=[{"type": "eq", "fun": lambda w: float(w.sum() - 1.0),
                      "jac": lambda w: np.ones_like(w)}],
        options={"maxiter": 500, "ftol": 1e-12},
    )
    if not result.success or not np.isfinite(result.x).all() or result.x.sum() <= 0:
        return initial, "equal_fallback"
    weights = np.maximum(result.x, 0.0)
    return weights / weights.sum(), "optimized"


def fit_predict_models(
    X_train: pd.DataFrame, y_train: np.ndarray, X_predict: pd.DataFrame,
    model_names: tuple[str, ...], seed: int, threads: int,
) -> np.ndarray:
    result = np.empty((len(X_predict), len(model_names)), dtype=float)
    for j, name in enumerate(model_names):
        # All imputers, encoders, scaling and model parameters are fold-local.
        pipeline = make_pipeline(name, seed, threads)
        with threadpool_limits(limits=threads):
            pipeline.fit(X_train, y_train)
            result[:, j] = clean_log_predictions(pipeline.predict(X_predict))
    return result


def inner_oof(
    X: pd.DataFrame, y: np.ndarray, model_names: tuple[str, ...],
    folds: int, seed: int, threads: int,
) -> np.ndarray:
    predictions = np.full((len(X), len(model_names)), np.nan)
    splits = KFold(n_splits=folds, shuffle=True, random_state=seed)
    for train_idx, validation_idx in splits.split(X):
        predictions[validation_idx] = fit_predict_models(
            X.iloc[train_idx], y[train_idx], X.iloc[validation_idx],
            model_names, seed, threads,
        )
    if not np.isfinite(predictions).all():
        raise AssertionError("Each inner-fold row must have an OOF prediction.")
    return predictions


def evaluate(
    X: pd.DataFrame, y: np.ndarray, model_names: tuple[str, ...],
    outer_folds: int = 5, inner_folds: int = 3, seed: int = 42,
    threads: int = 1, blend: str = "nested", progress: bool = True,
) -> dict:
    y = np.asarray(y, dtype=float)
    if len(X) != len(y) or not model_names or len(set(model_names)) != len(model_names):
        raise ValueError("Invalid data length or model list.")
    if blend not in ("nested", "equal"):
        raise ValueError("Invalid blend strategy.")
    if not 2 <= outer_folds <= len(X):
        raise ValueError("Invalid number of outer folds.")
    if blend == "nested" and not 2 <= inner_folds <= len(X) - int(np.ceil(len(X) / outer_folds)):
        raise ValueError("Inner folds must fit in the smallest outer training partition.")

    outer = KFold(n_splits=outer_folds, shuffle=True, random_state=seed)
    base_oof = np.full((len(X), len(model_names)), np.nan)
    baseline_oof = np.full(len(X), np.nan)
    blend_oof = np.full(len(X), np.nan)
    fold_ids = np.full(len(X), -1, dtype=int)
    fold_records: list[dict] = []
    weight_records: list[dict] = []
    blend_key = "nested_blend" if blend == "nested" else "equal_blend"

    for fold, (train_idx, val_idx) in enumerate(outer.split(X), start=1):
        if progress:
            print(f"Outer fold {fold}/{outer_folds}: {len(train_idx)} train, {len(val_idx)} validation", flush=True)
        X_outer = X.iloc[train_idx]
        y_outer = y[train_idx]
        # Important: val_idx and y[val_idx] are never used to learn these weights.
        if blend == "nested":
            inner = inner_oof(X_outer, y_outer, model_names, inner_folds, seed + fold, threads)
            weights, status = fit_blend_weights(inner, y_outer)
        else:
            weights = np.full(len(model_names), 1.0 / len(model_names))
            status = "fixed_equal"
        pred = fit_predict_models(X_outer, y_outer, X.iloc[val_idx], model_names, seed, threads)
        base_oof[val_idx] = pred
        baseline_oof[val_idx] = y_outer.mean()
        blend_oof[val_idx] = pred @ weights
        assert (fold_ids[val_idx] == -1).all()
        fold_ids[val_idx] = fold

        weight_records.append({
            "fold": fold, "status": status,
            **{name: float(weights[j]) for j, name in enumerate(model_names)},
        })
        held_out = y[val_idx]
        scores = {"mean_log_baseline": log_rmse(held_out, baseline_oof[val_idx])}
        scores.update({name: log_rmse(held_out, pred[:, j]) for j, name in enumerate(model_names)})
        scores[blend_key] = log_rmse(held_out, blend_oof[val_idx])
        fold_records.extend({"fold": fold, "model": name, "log_rmse": score, "n_validation": len(val_idx)}
                            for name, score in scores.items())

    if (fold_ids < 1).any() or not np.isfinite(base_oof).all() or not np.isfinite(blend_oof).all():
        raise AssertionError("Outer validation coverage is incomplete.")
    metrics = {"mean_log_baseline": log_rmse(y, baseline_oof)}
    metrics.update({name: log_rmse(y, base_oof[:, j]) for j, name in enumerate(model_names)})
    metrics[blend_key] = log_rmse(y, blend_oof)
    return {
        "base_oof": base_oof, "baseline_oof": baseline_oof, "blend_oof": blend_oof,
        "fold_ids": fold_ids, "fold_records": fold_records, "weight_records": weight_records,
        "blend_key": blend_key, "metrics": metrics,
    }
