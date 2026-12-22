# House Price Prediction — Ames, Iowa

**Reproducible tabular regression | Python · scikit-learn · gradient boosting · nested cross-validation**

Predict residential sale prices from property characteristics using the Ames Housing data distributed by Kaggle's [House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) competition.

## Project overview

| Labeled training houses | Unlabeled test houses | Raw predictors | Target |
| ---: | ---: | ---: | --- |
| 1,460 | 1,459 | 79 | SalePrice (USD) |

The dataset schema, distinct IDs, positive target values and matching test/submission IDs were checked during the repository audit. The model minimizes error on `log1p(SalePrice)` and converts predictions back to dollars for the competition submission.

### What this project demonstrates

- Tabular feature engineering: floor area, bathrooms, property age, amenity flags, seasonal and quality interactions.
- Fold-local missing-value handling, one-hot encoding of unseen categories and scaling for regularized linear models.
- Six fixed model configurations: Ridge, Lasso, Elastic Net, XGBoost, LightGBM and CatBoost.
- Outer cross-validation of base models and a nonnegative weighted ensemble, whose weights are selected using only inner-fold predictions.
- Reproducible output files including fold assignments, metrics, out-of-fold predictions, diagnostics, model weights and Kaggle-ready submissions.

## Validation protocol

```mermaid
flowchart TD
    A["All labeled training rows"] --> B["Outer K-fold split"]
    B --> C["Outer training rows"]
    B --> D["Outer validation rows"]
    C --> E["Inner CV: fit complete pipelines"]
    E --> F["Learn blend weights from inner OOF"]
    C --> G["Fit complete base pipelines on outer training rows"]
    G --> H["Predict untouched outer validation rows"]
    F --> H
    D --> I["Score held-out predictions"]
    H --> I
    I --> J["Pool outer OOF log-RMSE"]
    J --> K["Optional full training refit"]
    K --> L["Predict separate unlabeled test data"]
```

All transformations that learn from data are fit inside their respective training partition. The test CSV is not read until outer validation is complete. Outlier filtering using observed prices and pre-CV target encoding/feature selection are not used in the maintained implementation. The `Id` column is excluded from model features.

### Verified smoke evaluation

The [GitHub Actions smoke run](https://github.com/jihongcha/House-Price-Prediction-Model/actions/runs/51007393415) passed five synthetic tests and completed end-to-end validation/inference on all 1,460 labeled rows and 1,459 unlabeled rows. This was the **three-model, three outer-fold, two inner-fold** configuration, not the full experiment.

| Model | Pooled OOF log-RMSE |
| --- | ---: |
| ridge | 0.139982 |
| elasticnet | 0.140668 |
| nested blend | 0.141886 |
| lasso | 0.143051 |
| mean log baseline | 0.399373 |

See [recorded smoke metrics](reports/smoke_metrics.csv).

### Verified full six-model evaluation

The [completed full GitHub Actions run](https://github.com/jihongcha/House-Price-Prediction-Model/actions/runs/51007786463) evaluated the six fixed model configurations and independently nested blend using **5 outer folds, 3 inner folds, seed 42**, all 1,460 training rows and the 1,459-row unlabeled test set for final inference.

| Model | Pooled OOF log-RMSE | Mean fold log-RMSE |
| --- | ---: | ---: |
| catboost | 0.125043 | 0.123651 |
| xgboost | 0.126977 | 0.125845 |
| nested blend | 0.129484 | 0.126403 |
| lightgbm | 0.130696 | 0.129162 |
| ridge | 0.138426 | 0.134446 |
| elasticnet | 0.139231 | 0.134274 |
| lasso | 0.142031 | 0.136630 |
| mean log baseline | 0.399573 | 0.398782 |

CatBoost had the lowest observed outer OOF error in this comparison; the nested blend did not outperform it. The base-model ranking is descriptive, not a separately validated estimate for a model selected after reviewing these scores. The default inference configuration remains the predeclared nested blend, and no blend weights or model hyperparameters were changed after inspecting the outer results.

[Full metrics CSV](reports/full_metrics.csv) · [Report provenance](reports/README.md) · [Actions run and downloadable artifacts](https://github.com/jihongcha/House-Price-Prediction-Model/actions/runs/51007786463)

The full run completed successfully. LightGBM emitted scikit-learn feature-name warnings when its consistently ordered dense arrays were passed to prediction; the warnings were not suppressed. No convergence warnings or failed steps were reported.
 The earlier experiment's validation estimates used leakage-prone preprocessing and blend selection, and are not claimed as independently validated scores. The original code, graphs, log, models and prediction file are retained in [legacy/](legacy/) for provenance. See the [validation audit](docs/validation-audit.md) for exact findings and limitations.

## Reproduce the experiment

Use **Python 3.11** (64-bit). Direct dependency versions are pinned; the report also records the actual installed versions, platform, seed, commit and input checksums.

```powershell
# Windows PowerShell, from the repository root
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe predict.py --output-dir outputs/full_run
```

On Linux/macOS:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python predict.py --output-dir outputs/full_run
```

For a faster verification without installing the three boosting packages:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-core.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe predict.py --models ridge,lasso,elasticnet --outer-folds 3 --inner-folds 2 --output-dir outputs/quick_run
```

The [GitHub Actions validation workflow](.github/workflows/validation.yml) runs synthetic tests and a three-model smoke experiment on changes to the maintained project, and supports a manually dispatched six-model run (or an explicit `[full-run]` marker on a maintained-project commit). Inspect its status and downloadable report under **Actions**.

The quick run uses fewer folds and models; do not compare its result directly with the full six-model experiment. Add `--validation-only` to evaluate without reading the test CSV. An equal-weight baseline ensemble can be selected with `--blend equal`; do not tune or select strategies on the reported outer scores and then portray those scores as an independent final test.

| Output | Description |
| --- | --- |
| `metrics.csv` | Pooled outer OOF log-RMSE, mean and standard deviation across folds |
| `fold_metrics.csv` | Per-model scores on each validation partition |
| `outer_fold_weights.csv` | Weights learned on each outer training partition |
| `oof_predictions.csv` | Fold IDs and predicted/observed log prices for every training row |
| `validation_diagnostics.png` | Held-out predicted-vs-observed and residual plots |
| `run_report.json` | Data checksums, environment, configuration, metrics and inference weights |
| `submission.csv` | Original test IDs and nonnegative price predictions, if inference is run |
| `models/*.joblib` | Optional full fitted pipelines, created with `--save-models` |

Choose a fresh output directory for each run. Outputs are ignored by Git by default. Only load serialized models you generated and trust; the legacy pickles are not used by the maintained pipeline.

## Repository structure

```text
.
├── predict.py                 # maintained command-line entry point
├── src/
│   ├── features.py            # deterministic row-wise features
│   ├── models.py              # fold-local pipelines and six model configurations
│   ├── validation.py          # outer CV and inner OOF ensemble learning
│   └── train.py               # input checks, reports, final inference
├── data/                      # original competition inputs and attribution
├── docs/validation-audit.md   # leakage audit and evaluation protocol
├── tests/                     # synthetic regression tests
├── requirements.txt
├── requirements-core.txt
└── legacy/                    # untouched original script and historical artifacts
```

## Data source and limitations

The original data originates from Dean De Cock's Ames Housing dataset and Kaggle's competition. See [data/README.md](data/README.md) for attribution and dataset information. This is an educational regression exercise, not an appraisal service or a model validated for new cities or market conditions. Random cross-validation within the same dataset does not establish temporal or geographic generalization.
