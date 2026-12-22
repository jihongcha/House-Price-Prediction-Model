"""Command-line entry point for leakage-aware validation and final predictions."""
from __future__ import annotations

import argparse
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .models import DEFAULT_MODELS, make_pipeline
from .validation import clean_log_predictions, evaluate, fit_blend_weights


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_train(path: Path) -> tuple[pd.DataFrame, np.ndarray, pd.Series]:
    train = pd.read_csv(path)
    if not {"Id", "SalePrice"} <= set(train.columns):
        raise ValueError("Training CSV must contain Id and SalePrice.")
    if train["Id"].isna().any() or not train["Id"].is_unique:
        raise ValueError("Training IDs must be unique and nonmissing.")
    y_price = pd.to_numeric(train["SalePrice"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(y_price).all() or (y_price <= 0).any():
        raise ValueError("SalePrice must contain finite, strictly positive prices.")
    X = train.drop(columns=["Id", "SalePrice"])
    if X.empty:
        raise ValueError("No training rows or predictors.")
    return X, np.log1p(y_price), train["Id"]


def read_test(path: Path, X_train: pd.DataFrame, train_ids: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    test = pd.read_csv(path)
    if "Id" not in test or "SalePrice" in test:
        raise ValueError("Test data must contain Id and no SalePrice column.")
    ids = test["Id"]
    if ids.isna().any() or not ids.is_unique or ids.isin(train_ids).any():
        raise ValueError("Test IDs must be unique, nonmissing and disjoint from training IDs.")
    X = test.drop(columns=["Id"])
    if set(X.columns) != set(X_train.columns) or X.empty:
        raise ValueError("Train/test predictor schemas differ or test is empty.")
    # Validation is already complete. Match the training column order for inference.
    return X.loc[:, X_train.columns], ids


def environment_record() -> dict:
    names = ["numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl",
             "matplotlib", "xgboost", "lightgbm", "catboost"]
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        commit = None
    return {"python": platform.python_version(), "platform": platform.platform(),
            "git_commit": commit, "packages": versions}


def save_validation_plots(output_dir: Path, y: np.ndarray, result: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = result["blend_oof"]
    metric = result["metrics"][result["blend_key"]]
    low, high = min(float(y.min()), float(p.min())), max(float(y.max()), float(p.max()))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), constrained_layout=True)
    axes[0].scatter(y, p, alpha=0.45, s=12, color="#146b82", edgecolors="none")
    axes[0].plot([low, high], [low, high], color="#555555", linestyle="--", linewidth=1)
    axes[0].set(xlabel="Observed log1p(SalePrice)", ylabel="Out-of-fold predicted log1p(SalePrice)",
                title=f"Held-out predictions | RMSE {metric:.4f}")
    axes[1].scatter(p, y - p, alpha=0.45, s=12, color="#146b82", edgecolors="none")
    axes[1].axhline(0, color="#555555", linestyle="--", linewidth=1)
    axes[1].set(xlabel="Out-of-fold predicted log price", ylabel="Observed − predicted log price",
                title="Out-of-fold residuals")
    fig.savefig(output_dir / "validation_diagnostics.png", dpi=160)
    plt.close(fig)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--test", type=Path, default=Path("data/test.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/house_prices"))
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS),
                        help="Comma-separated subset of: " + ", ".join(DEFAULT_MODELS))
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--blend", choices=["nested", "equal"], default="nested")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--validation-only", action="store_true",
                        help="Do not read the competition test data or fit final models.")
    parser.add_argument("--save-models", action="store_true",
                        help="Save full fitted preprocessing/model pipelines, not bare estimators.")
    args = parser.parse_args(argv)
    model_names = tuple(name.strip().lower() for name in args.models.split(",") if name.strip())
    if not model_names or len(set(model_names)) != len(model_names) or set(model_names) - set(DEFAULT_MODELS):
        parser.error("Choose a nonempty, unique list of supported model names.")
    if args.threads < 1 or args.seed < 0 or args.seed > 2**32 - 100:
        parser.error("Threads must be positive and the seed must be between 0 and 2**32-100.")
    if args.validation_only and args.save_models:
        parser.error("--save-models requires final training; omit --validation-only.")
    args.model_names = model_names
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output = args.output_dir
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Choose a new or empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)

    # All labeled rows are kept; no target-conditioned removal of validation examples.
    X, y, train_ids = read_train(args.train)
    print(f"Training data: {len(X)} labeled rows, {X.shape[1]} raw predictors", flush=True)
    result = evaluate(
        X, y, args.model_names, args.outer_folds, args.inner_folds,
        args.seed, args.threads, args.blend,
    )
    fold_metrics = pd.DataFrame(result["fold_records"])
    fold_metrics.to_csv(output / "fold_metrics.csv", index=False)
    pd.DataFrame(result["weight_records"]).to_csv(output / "outer_fold_weights.csv", index=False)
    metrics = pd.DataFrame([
        {"model": key, "pooled_oof_log_rmse": value,
         "mean_fold_log_rmse": fold_metrics.loc[fold_metrics["model"] == key, "log_rmse"].mean(),
         "std_fold_log_rmse": fold_metrics.loc[fold_metrics["model"] == key, "log_rmse"].std(ddof=0)}
        for key, value in result["metrics"].items()
    ]).sort_values("pooled_oof_log_rmse")
    metrics.to_csv(output / "metrics.csv", index=False)

    oof = pd.DataFrame({"Id": train_ids.to_numpy(), "fold": result["fold_ids"], "actual_log1p": y,
                        "pred_mean_log_baseline": result["baseline_oof"],
                        "pred_" + result["blend_key"]: result["blend_oof"]})
    for j, name in enumerate(args.model_names):
        oof["pred_" + name] = result["base_oof"][:, j]
    oof.to_csv(output / "oof_predictions.csv", index=False)
    save_validation_plots(output, y, result)
    report = {
        "status": "validation_complete", "training_rows": len(X), "raw_predictors": X.shape[1],
        "metric": "RMSE on log1p(SalePrice); pooled over the outer held-out predictions",
        "seed": args.seed, "outer_folds": args.outer_folds, "inner_folds": args.inner_folds,
        "model_names": list(args.model_names), "blend": args.blend, "threads": args.threads,
        "outer_oof_metrics": result["metrics"], "outer_fold_weights": result["weight_records"],
        "train_sha256": file_sha256(args.train), "environment": environment_record(),
        "test_labels_used": False,
    }
    print(metrics.to_string(index=False), flush=True)

    if not args.validation_only:
        # Only after outer validation is finished do we read the unlabeled test CSV.
        # Full-training OOF weights are for inference only, NOT a new validation score.
        if args.blend == "nested":
            weights, status = fit_blend_weights(result["base_oof"], y)
        else:
            weights = np.full(len(args.model_names), 1.0 / len(args.model_names))
            status = "fixed_equal"
        X_test, test_ids = read_test(args.test, X, train_ids)
        predictions = np.empty((len(X_test), len(args.model_names)))
        for j, name in enumerate(args.model_names):
            pipeline = make_pipeline(name, args.seed, args.threads)
            # Full-data fitting is appropriate only after evaluation is complete.
            with threadpool_limits(limits=args.threads):
                pipeline.fit(X, y)
                predictions[:, j] = clean_log_predictions(pipeline.predict(X_test))
            if args.save_models:
                models_dir = output / "models"
                models_dir.mkdir(exist_ok=True)
                joblib.dump(pipeline, models_dir / f"{name}.joblib", compress=3)
        prices = np.expm1(predictions @ weights)
        if not np.isfinite(prices).all() or (prices < 0).any() or len(prices) != len(test_ids):
            raise ValueError("Invalid final prices.")
        pd.DataFrame({"Id": test_ids.to_numpy(), "SalePrice": prices}).to_csv(
            output / "submission.csv", index=False,
        )
        report.update({
            "status": "validation_and_inference_complete",
            "test_rows": len(X_test), "test_sha256": file_sha256(args.test),
            "final_weights_for_inference_only": {
                name: float(weights[j]) for j, name in enumerate(args.model_names)
            },
            "final_weight_status": status,
            "saved_pipeline_artifacts": args.save_models,
        })

    (output / "run_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Outputs saved to {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
