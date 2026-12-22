# Validation audit and correction

## Original pipeline findings

| Original design | Risk | Maintained implementation |
| --- | --- | --- |
| Concatenated training and unlabeled test rows before imputation, learned neighborhood statistics, KNN imputation, skew selection and one-hot encoding | Transductive preprocessing and validation-fold contamination; it treats the whole data pool as available while estimating held-out performance | No train/test concatenation. Predetermined row-level features; all learned preprocessing fits inside each fold. |
| Target encoder fit on every labeled training row before CV | Direct target leakage into validation encodings | No target encoding; fold-local one-hot encoding with unseen categories handled safely. |
| LassoCV-driven supervised feature selection fit using all labels before CV | Validation labels influence retained features | Remove supervised feature selection. Keep the full engineered feature set; regularization handles complexity. |
| Standardization and variance filtering fit before cross-validation | Outer validation data influence learned transformations | Scaling is inside the linear model pipelines. No globally learned variance filter. |
| Removed high-area, low-price outliers using targets before splitting | Target-dependent exclusion changes the evaluation population and favors easier data | Include every labeled observation in all outer evaluation folds. |
| Tuned blend weights on OOF predictions and reported their training objective | Model-selection optimism; layer-2 learner sees all evaluation targets | Fit blend weights using inner OOF data inside each outer training partition and evaluate on the untouched outer validation partition. |
| Optional Optuna tuning used preprocessed features and reused CV scores | Additional leakage and tuning optimism if enabled | Fixed, explicit model hyperparameters. Any future tuning belongs inside the outer training partition. |
| Bare estimator pickles saved separately from preprocessing | Unreproducible prediction pipeline | Optional complete fitted pipelines saved after final fit, with environment/inputs recorded. |

## Current evaluation protocol

1. Use all 1,460 original labeled examples and exclude Id from features. Transform positive prices with log1p; this is a pointwise transformation, not a learned parameter.
2. Make an outer seeded shuffled KFold split (default five).
3. For each outer training partition, generate inner OOF predictions independently for each model (default three inner folds). Every preprocessing stage is fit on that inner training fold. Learn nonnegative weights summing to one by constrained least squares on inner OOF predictions, or use predeclared equal weights.
4. Refit each complete model pipeline on the outer training partition. Predict the outer validation partition and apply weights learned in step 3. Only here use validation targets for scoring.
5. Pool all held-out predictions for log-RMSE; report per-fold metrics as supplementary information. Report the fold-local mean-log-price baseline and base model metrics.
6. After validation, compute final inference weights using the base OOF matrix from all training rows. Fit each complete model on all labeled data and transform separate test rows. Do **not** report the loss used to fit these final weights as another independent score.

The default outer prediction matrix is not used to select and report an optimized outer blend on the same targets. The final inference weights have a different purpose than the outer-fold weights.

## Tests and limitations

- Synthetic tests cover row-local feature engineering, training-only imputation and unseen categories, constrained weights, outer coverage and invariance of first-fold predictions/weights when its held-out targets are changed.
- Model configurations, engineered features and evaluation strategy reflect prior project exploration. This is a more defensible estimate within the dataset; it is not an untouched external holdout or proof of generalization to future sales.
- No hyperparameter selection is performed outside an outer training partition. If further experiments select models using these outer scores, report that selection and consider a new independent holdout or nested selection protocol.
- Random CV assumes reasonably comparable rows. A chronological or geographic split may be more appropriate for a real deployment.
- Package versions are pinned as a reproducibility target, not a security audit or full transitive lock.
- The maintained smoke and full workflows completed; their actual outer-fold results are recorded in [reports](../reports/README.md). LightGBM emitted feature-name warnings for dense arrays, not convergence errors. The historical score in legacy/ is retained solely as provenance.
