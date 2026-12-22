# Verified evaluation reports

- [Smoke metrics](smoke_metrics.csv): extracted from the completed [GitHub Actions validation run](https://github.com/nanibot1/House-Price-Prediction-Model/actions/runs/51007393415). Three linear models, three outer folds, two inner folds; all five synthetic tests passed. Values match the six-decimal precision printed by the pipeline. The workflow's artifact includes the original metrics file, run configuration and validation diagnostics.
- Full six-model evaluation is separate. Do not compare the quick and full runs as if they used identical splits or candidate models.

All reported metrics are outer held-out results; neither test labels nor sample-submission predictions are used. No historical leaked score is included.
