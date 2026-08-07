# =============================================================================
# House Prices: Advanced Regression Techniques — Improved Template
# https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques
# =============================================================================

# ── 1. IMPORTS ────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew

# Preprocessing & Pipelines
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.impute import KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

# Feature selection
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LassoCV
from sklearn.feature_selection import SelectFromModel

# Models
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.ensemble import StackingRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
import category_encoders as ce

# Tuning & Validation
from sklearn.model_selection import RepeatedKFold, cross_val_score, KFold
import optuna
from optuna.samplers import TPESampler
optuna.logging.set_verbosity(optuna.logging.WARNING)

# Metrics & Utilities
from sklearn.metrics import mean_squared_error
import joblib
import logging
import warnings
warnings.filterwarnings("ignore")

# ── 2. REPRODUCIBILITY & LOGGING ─────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)

logging.basicConfig(
    filename="training.log",
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger()

def log_print(msg):
    print(msg)
    log.info(msg)

# ── 3. LOAD DATA ──────────────────────────────────────────────────────────────
train = pd.read_csv("train.csv")
test  = pd.read_csv("test.csv")
log_print(f"Train: {train.shape} | Test: {test.shape}")

test_ids = test["Id"]

# ── 4. OUTLIER REMOVAL ────────────────────────────────────────────────────────
# Known outliers: large houses sold unusually cheap (visible in EDA scatter)
train = train[~((train["GrLivArea"] > 4000) & (train["SalePrice"] < 200000))]
train = train[~((train["LotArea"] > 100000) & (train["SalePrice"] < 200000))]
train = train.reset_index(drop=True)
log_print(f"After outlier removal — Train: {train.shape}")

# ── 5. EDA ────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(train["SalePrice"], kde=True, ax=axes[0])
axes[0].set_title("SalePrice — Original")
sns.histplot(np.log1p(train["SalePrice"]), kde=True, ax=axes[1])
axes[1].set_title("SalePrice — log1p")
plt.tight_layout()
plt.savefig("target_distribution.png", dpi=150)
plt.close()

# ── 6. TARGET TRANSFORM ───────────────────────────────────────────────────────
y = np.log1p(train["SalePrice"])
train.drop(columns=["SalePrice"], inplace=True)

# ── 7. COMBINE FOR PREPROCESSING ─────────────────────────────────────────────
all_data = pd.concat([train, test], axis=0).reset_index(drop=True)
all_data.drop(columns=["Id"], inplace=True)
n_train = len(train)

# ── 8. ORDINAL ENCODING (preserves rank order) ────────────────────────────────
quality_map    = ["Po", "Fa", "TA", "Gd", "Ex"]
exposure_map   = ["No", "Mn", "Av", "Gd"]
finish_map     = ["Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"]
fence_map      = ["MnWw", "GdWo", "MnPrv", "GdPrv"]
functional_map = ["Sal", "Sev", "Maj2", "Maj1", "Mod", "Min2", "Min1", "Typ"]

ORDINAL_COLS = {
    "ExterQual"   : quality_map,
    "ExterCond"   : quality_map,
    "BsmtQual"    : ["None"] + quality_map,
    "BsmtCond"    : ["None"] + quality_map,
    "HeatingQC"   : quality_map,
    "KitchenQual" : quality_map,
    "FireplaceQu" : ["None"] + quality_map,
    "GarageQual"  : ["None"] + quality_map,
    "GarageCond"  : ["None"] + quality_map,
    "PoolQC"      : ["None"] + quality_map,
    "BsmtExposure": ["None"] + exposure_map,
    "BsmtFinType1": ["None"] + finish_map,
    "BsmtFinType2": ["None"] + finish_map,
    "Fence"       : ["None"] + fence_map,
    "Functional"  : functional_map,
    "LandSlope"   : ["Gtl", "Mod", "Sev"],
    "LotShape"    : ["IR3", "IR2", "IR1", "Reg"],
    "GarageFinish": ["None", "Unf", "RFn", "Fin"],
    "PavedDrive"  : ["N", "P", "Y"],
}

for col, order in ORDINAL_COLS.items():
    all_data[col] = all_data[col].fillna("None")
    mapping = {v: i for i, v in enumerate(order)}
    all_data[col] = all_data[col].map(mapping).fillna(0).astype(int)

# ── 9. FILL REMAINING MISSING VALUES ─────────────────────────────────────────
# Categorical → "None"
cat_fill_none = [
    "MiscFeature", "Alley", "GarageType",
    "MasVnrType", "MSSubClass",
]
for col in cat_fill_none:
    if col in all_data.columns:
        all_data[col] = all_data[col].fillna("None")

# Numeric → 0
num_fill_zero = [
    "GarageYrBlt", "GarageArea", "GarageCars",
    "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF",
    "BsmtFullBath", "BsmtHalfBath", "MasVnrArea",
]
for col in num_fill_zero:
    if col in all_data.columns:
        all_data[col] = all_data[col].fillna(0)

# LotFrontage → neighborhood median
all_data["LotFrontage"] = (
    all_data.groupby("Neighborhood")["LotFrontage"]
    .transform(lambda x: x.fillna(x.median()))
)

# Remaining cats → mode
for col in all_data.select_dtypes(include="object").columns:
    all_data[col] = all_data[col].fillna(all_data[col].mode()[0])

# Remaining nums → KNN impute (smarter than median)
num_cols_with_na = [c for c in all_data.select_dtypes(include=[np.number]).columns
                    if all_data[c].isnull().any()]
if num_cols_with_na:
    knn_imp = KNNImputer(n_neighbors=5)
    all_data[num_cols_with_na] = knn_imp.fit_transform(all_data[num_cols_with_na])

log_print(f"Missing after imputation: {all_data.isnull().sum().sum()}")

# ── 10. TARGET ENCODING (high-cardinality categoricals) ───────────────────────
# Fit only on train portion to avoid leakage
HIGH_CARD_COLS = ["Neighborhood", "MSSubClass", "Exterior1st", "Exterior2nd"]

te = ce.TargetEncoder(cols=HIGH_CARD_COLS, smoothing=10)
all_data_train = all_data.iloc[:n_train].copy()
all_data_test  = all_data.iloc[n_train:].copy()

te.fit(all_data_train[HIGH_CARD_COLS], y)

train_encoded = te.transform(all_data_train[HIGH_CARD_COLS])
test_encoded  = te.transform(all_data_test[HIGH_CARD_COLS])

encoded_all = pd.concat([train_encoded, test_encoded], axis=0).reset_index(drop=True)

all_data = all_data.reset_index(drop=True)
all_data[HIGH_CARD_COLS] = encoded_all[HIGH_CARD_COLS]

# ── 11. FEATURE ENGINEERING ───────────────────────────────────────────────────
# Totals
all_data["TotalSF"]       = all_data["TotalBsmtSF"] + all_data["1stFlrSF"] + all_data["2ndFlrSF"]
all_data["TotalBathrooms"] = (all_data["FullBath"] + 0.5 * all_data["HalfBath"] +
                               all_data["BsmtFullBath"] + 0.5 * all_data["BsmtHalfBath"])
all_data["TotalPorchSF"]  = (all_data["OpenPorchSF"] + all_data["EnclosedPorch"] +
                               all_data["3SsnPorch"] + all_data["ScreenPorch"])

# Binary flags
all_data["HasPool"]      = (all_data["PoolArea"] > 0).astype(int)
all_data["Has2ndFloor"]  = (all_data["2ndFlrSF"] > 0).astype(int)
all_data["HasGarage"]    = (all_data["GarageArea"] > 0).astype(int)
all_data["HasFireplace"] = (all_data["Fireplaces"] > 0).astype(int)
all_data["HasBasement"]  = (all_data["TotalBsmtSF"] > 0).astype(int)

# Age features
all_data["HouseAge"]     = all_data["YrSold"] - all_data["YearBuilt"]
all_data["RemodAge"]     = all_data["YrSold"] - all_data["YearRemodAdd"]
all_data["IsNew"]        = (all_data["YearBuilt"] == all_data["YrSold"]).astype(int)

# Interaction terms (key price drivers)
all_data["Qual_TotalSF"]    = all_data["OverallQual"] * all_data["TotalSF"]
all_data["Qual_GrLivArea"]  = all_data["OverallQual"] * all_data["GrLivArea"]
all_data["Qual_GarageArea"] = all_data["OverallQual"] * all_data["GarageArea"]
all_data["Qual_Age"]        = all_data["OverallQual"] * all_data["HouseAge"]

# Polynomial features (top numeric predictors)
for col in ["TotalSF", "GrLivArea", "OverallQual"]:
    all_data[f"{col}_sq"] = all_data[col] ** 2

# Cyclical encoding for month sold
all_data["MoSold_sin"] = np.sin(2 * np.pi * all_data["MoSold"] / 12)
all_data["MoSold_cos"] = np.cos(2 * np.pi * all_data["MoSold"] / 12)
all_data.drop(columns=["MoSold"], inplace=True)

# ── 12. SKEW CORRECTION ───────────────────────────────────────────────────────
numeric_feats = all_data.select_dtypes(include=[np.number]).columns
skewness = all_data[numeric_feats].apply(lambda x: skew(x.dropna())).sort_values(ascending=False)
skewed_feats = skewness[abs(skewness) > 0.75].index
all_data[skewed_feats] = np.log1p(all_data[skewed_feats].clip(lower=0))

# ── 13. ONE-HOT ENCODE REMAINING CATEGORICALS ─────────────────────────────────
all_data = pd.get_dummies(all_data)
log_print(f"Features after encoding: {all_data.shape[1]}")

# ── 14. TRAIN / TEST SPLIT & SCALING ─────────────────────────────────────────
X_train = all_data.iloc[:n_train].values
X_test  = all_data.iloc[n_train:].values

# Scale ONLY fit on train to prevent leakage
scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# ── 15. FEATURE SELECTION ─────────────────────────────────────────────────────
# Drop near-zero variance features
vt = VarianceThreshold(threshold=0.01)
X_train = vt.fit_transform(X_train)
X_test  = vt.transform(X_test)

# Use Lasso to select most impactful features
lasso_sel = SelectFromModel(LassoCV(cv=5, random_state=SEED, max_iter=5000), threshold="median")
X_train = lasso_sel.fit_transform(X_train, y)
X_test  = lasso_sel.transform(X_test)

log_print(f"Features after selection: {X_train.shape[1]}")

# ── 16. CROSS-VALIDATION SETUP ────────────────────────────────────────────────
# RepeatedKFold = more stable RMSE estimate than single KFold
rkf = RepeatedKFold(n_splits=5, n_repeats=3, random_state=SEED)
kf  = KFold(n_splits=5, shuffle=True, random_state=SEED)   # for Optuna (speed)

def rmse_cv(model, X=X_train, cv=rkf):
    scores = cross_val_score(model, X, y, scoring="neg_mean_squared_error", cv=cv, n_jobs=-1)
    rmse_scores = np.sqrt(-scores)
    return rmse_scores.mean(), rmse_scores.std()

# ── 17. BASELINE MODELS ───────────────────────────────────────────────────────
base_models = {
    "Ridge"     : Ridge(alpha=10),
    "Lasso"     : Lasso(alpha=0.001),
    "ElasticNet": ElasticNet(alpha=0.001, l1_ratio=0.5),
    "XGBoost"   : XGBRegressor(n_estimators=2000, learning_rate=0.05,
                                max_depth=4, subsample=0.8,
                                colsample_bytree=0.8, random_state=SEED,
                                n_jobs=-1, verbosity=0),
    "LightGBM"  : LGBMRegressor(n_estimators=2000, learning_rate=0.05,
                                 num_leaves=31, random_state=SEED,
                                 n_jobs=-1, verbose=-1),
    "CatBoost"  : CatBoostRegressor(iterations=2000, learning_rate=0.05,
                                     depth=6, random_seed=SEED,
                                     verbose=0),
}

log_print("\n── Cross-Validated RMSE (lower is better) ──")
results = {}
for name, model in base_models.items():
    mean, std = rmse_cv(model)
    results[name] = mean
    log_print(f"  {name:<12}  RMSE = {mean:.5f}  ±{std:.5f}")

# ── 18. OPTUNA HYPERPARAMETER TUNING ─────────────────────────────────────────
def tune_xgb(n_trials=50):
    def objective(trial):
        params = dict(
            n_estimators     = trial.suggest_int("n_estimators", 500, 3000),
            learning_rate    = trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            max_depth        = trial.suggest_int("max_depth", 3, 8),
            subsample        = trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree = trial.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_alpha        = trial.suggest_float("reg_alpha", 1e-4, 10, log=True),
            reg_lambda       = trial.suggest_float("reg_lambda", 1e-4, 10, log=True),
            min_child_weight = trial.suggest_int("min_child_weight", 1, 10),
            gamma            = trial.suggest_float("gamma", 0, 5),
            random_state     = SEED, verbosity=0, n_jobs=-1,
        )
        return rmse_cv(XGBRegressor(**params), cv=kf)[0]
    study = optuna.create_study(direction="minimize", sampler=TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    log_print(f"Best XGBoost RMSE: {study.best_value:.5f}")
    log_print(f"Best XGBoost params: {study.best_params}")
    return study.best_params

def tune_lgbm(n_trials=50):
    def objective(trial):
        params = dict(
            n_estimators  = trial.suggest_int("n_estimators", 500, 3000),
            learning_rate = trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            num_leaves    = trial.suggest_int("num_leaves", 20, 150),
            max_depth     = trial.suggest_int("max_depth", 3, 12),
            subsample     = trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree = trial.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_alpha     = trial.suggest_float("reg_alpha", 1e-4, 10, log=True),
            reg_lambda    = trial.suggest_float("reg_lambda", 1e-4, 10, log=True),
            random_state  = SEED, n_jobs=-1, verbose=-1,
        )
        return rmse_cv(LGBMRegressor(**params), cv=kf)[0]
    study = optuna.create_study(direction="minimize", sampler=TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    log_print(f"Best LightGBM RMSE: {study.best_value:.5f}")
    log_print(f"Best LightGBM params: {study.best_params}")
    return study.best_params

# Uncomment to run tuning:
# xgb_params  = tune_xgb(n_trials=50)
# lgbm_params = tune_lgbm(n_trials=50)
# base_models["XGBoost"]  = XGBRegressor(**xgb_params, random_state=SEED, verbosity=0)
# base_models["LightGBM"] = LGBMRegressor(**lgbm_params, random_state=SEED, verbose=-1)

# ── 19. WEIGHTED BLENDING (tuned via Optuna) ──────────────────────────────────
# First, get out-of-fold predictions for each model
def get_oof_preds(model, X=X_train, cv=kf):
    oof = np.zeros(len(X))
    for tr_idx, val_idx in cv.split(X, y):
        clone = joblib.load  # trick: deepcopy via clone
        m = type(model)(**model.get_params()) if hasattr(model, "get_params") else model
        m.fit(X[tr_idx], y.iloc[tr_idx])
        oof[val_idx] = m.predict(X[val_idx])
    return oof

print("\nGenerating OOF predictions for blending...")
oof_preds = {}
test_preds = {}
for name, model in base_models.items():
    oof_preds[name] = get_oof_preds(model)
    model.fit(X_train, y)
    test_preds[name] = model.predict(X_test)
    joblib.dump(model, f"model_{name.lower()}.pkl")    # save fitted model
    log_print(f"  {name} OOF RMSE: {np.sqrt(mean_squared_error(y, oof_preds[name])):.5f}")

# Tune blend weights with Optuna
model_names = list(base_models.keys())

def blend_objective(trial):
    weights = np.array([trial.suggest_float(f"w_{n}", 0.0, 1.0) for n in model_names])
    weights /= weights.sum()
    blended = sum(w * oof_preds[n] for w, n in zip(weights, model_names))
    return np.sqrt(mean_squared_error(y, blended))

blend_study = optuna.create_study(direction="minimize", sampler=TPESampler(seed=SEED))
blend_study.optimize(blend_objective, n_trials=200, show_progress_bar=True)

best_weights = np.array([blend_study.best_params[f"w_{n}"] for n in model_names])
best_weights /= best_weights.sum()

log_print("\n── Optimised Blend Weights ──")
for name, w in zip(model_names, best_weights):
    log_print(f"  {name:<12}: {w:.4f}")
log_print(f"Blended OOF RMSE: {blend_study.best_value:.5f}")

# ── 20. FINAL PREDICTIONS ─────────────────────────────────────────────────────
blended_test = sum(w * test_preds[n] for w, n in zip(best_weights, model_names))
final_preds  = np.expm1(blended_test)     # reverse log1p

# ── 21. SUBMISSION ────────────────────────────────────────────────────────────
submission = pd.DataFrame({"Id": test_ids, "SalePrice": final_preds})
submission.to_csv("submission.csv", index=False)
log_print(f"\n✅ submission.csv saved — {len(submission)} rows")
print(submission.describe())