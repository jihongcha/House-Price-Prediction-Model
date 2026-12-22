"""Fold-local preprocessing pipelines and fixed model configurations."""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .features import engineer_features

DEFAULT_MODELS = ("ridge", "lasso", "elasticnet", "xgboost", "lightgbm", "catboost")
LINEAR_MODELS = {"ridge", "lasso", "elasticnet"}


def make_pipeline(name: str, seed: int = 42, threads: int = 1) -> Pipeline:
    """Return a new unfitted pipeline; every fit learns only its supplied rows."""
    if name not in DEFAULT_MODELS:
        raise ValueError(f"Unknown model: {name}")
    if threads < 1:
        raise ValueError("threads must be positive")

    numeric_steps = [
        ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
    ]
    if name in LINEAR_MODELS:
        numeric_steps.append(("scale", StandardScaler()))

    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="__MISSING__", keep_empty_features=True)),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64)),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), make_column_selector(dtype_include=np.number)),
        ("categorical", categorical, make_column_selector(dtype_exclude=np.number)),
    ], remainder="drop", sparse_threshold=0.0)

    if name == "ridge":
        model = Ridge(alpha=10.0)
    elif name == "lasso":
        model = Lasso(alpha=0.001, max_iter=20_000)
    elif name == "elasticnet":
        model = ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=20_000)
    elif name == "xgboost":
        from xgboost import XGBRegressor
        model = XGBRegressor(
            n_estimators=800, learning_rate=0.03, max_depth=4, subsample=0.8,
            colsample_bytree=0.8, reg_lambda=1.0, objective="reg:squarederror",
            random_state=seed, n_jobs=threads, tree_method="hist", verbosity=0,
        )
    elif name == "lightgbm":
        from lightgbm import LGBMRegressor
        model = LGBMRegressor(
            n_estimators=800, learning_rate=0.03, num_leaves=20, max_depth=6,
            min_child_samples=15, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, reg_lambda=1.0, random_state=seed,
            n_jobs=threads, deterministic=True, force_col_wise=True, verbosity=-1,
        )
    else:
        from catboost import CatBoostRegressor
        model = CatBoostRegressor(
            iterations=800, learning_rate=0.04, depth=6, loss_function="RMSE",
            random_seed=seed, thread_count=threads, verbose=False,
            allow_writing_files=False,
        )

    return Pipeline([
        ("features", FunctionTransformer(engineer_features, validate=False)),
        ("preprocess", preprocessor),
        ("model", model),
    ])
