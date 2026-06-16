"""
Yogyank Entitlement Score - Fixed Baseline Training Script
Fixes applied: leakage removal, proper pipeline, reproducibility, validation hygiene.
"""

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# ── Constants ────────────────────────────────────────────────────────────────
RANDOM_STATE = 42
DATA_PATH = "farmer_scoring_sample_yogyank_round1.csv"
OUTPUT_DIR = Path("outputs")

# Features deliberately chosen: NO future-information columns included.
# Excluded:
#   - defaulted_in_next_12_months  → future-information leakage (known only after 12 months)
#   - farmer_id, application_year  → identifiers / time proxies, not causal features
#   - target_entitlement_score     → this IS the target; never a feature
NUMERIC_FEATURES = [
    "land_area_acres",
    "historical_repayment_score",
    "annual_income_inr",
    "liability_ratio_pct",
    "rainfall_deviation_pct",
    "ndvi_score",
]
CATEGORICAL_FEATURES = [
    "district",
    "crop_type",
    "pm_kisan_status",
    "irrigation_type",
    "land_ownership",
    "soil_type",
    "sales_channel",
]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "target_entitlement_score"

# ── Preprocessing note ───────────────────────────────────────────────────────
# pm_kisan_status is kept as a feature for the model to learn its relationship
# to the score. The -150 business rule in the broken script was WRONG: it
# hard-codes policy logic into training labels, making the model learn a
# circular dependency and coupling model to policy. Policy adjustments must be
# applied POST-PREDICTION as a separate scoring layer.


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows, {df.shape[1]} columns.")
    return df


def build_pipeline() -> Pipeline:
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, NUMERIC_FEATURES),
        ("cat", categorical_transformer, CATEGORICAL_FEATURES),
    ])
    model = XGBRegressor(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        n_jobs=1,
        tree_method="hist",
        verbosity=0,
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
    }


def train():
    OUTPUT_DIR.mkdir(exist_ok=True)

    df = load_data(DATA_PATH)

    # Validate required columns exist
    missing = [c for c in ALL_FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in dataset: {missing}")

    X = df[ALL_FEATURES].copy()
    y = df[TARGET].copy()

    # ── Hold-out split (stratification not applicable for regression) ─────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, shuffle=True
    )
    print(f"Train: {len(X_train)} rows | Test (hold-out): {len(X_test)} rows")

    # ── Cross-validation on training set only ─────────────────────────────────
    pipeline = build_pipeline()
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="r2")
    print(f"CV R2 (5-fold on train): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # ── Final fit on full training set ────────────────────────────────────────
    pipeline.fit(X_train, y_train)

    # ── Hold-out evaluation ───────────────────────────────────────────────────
    preds = pipeline.predict(X_test)
    holdout_metrics = evaluate(y_test.values, preds)
    print(f"Hold-out → R2: {holdout_metrics['r2']} | MAE: {holdout_metrics['mae']} | RMSE: {holdout_metrics['rmse']}")

    # ── Artifacts ─────────────────────────────────────────────────────────────
    joblib.dump(pipeline, OUTPUT_DIR / "xgboost_pipeline.pkl")
    print("Pipeline saved → outputs/xgboost_pipeline.pkl")

    with open(OUTPUT_DIR / "feature_list.json", "w") as f:
        json.dump({"numeric": NUMERIC_FEATURES, "categorical": CATEGORICAL_FEATURES}, f, indent=2)
    print("Feature list saved → outputs/feature_list.json")

    summary = {
        "cv_r2_mean": round(float(cv_scores.mean()), 4),
        "cv_r2_std": round(float(cv_scores.std()), 4),
        "holdout": holdout_metrics,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "random_state": RANDOM_STATE,
        "excluded_features": ["defaulted_in_next_12_months", "farmer_id", "application_year"],
        "note": (
            "defaulted_in_next_12_months excluded: future-information leakage. "
            "Policy adjustment (pm_kisan_status -150) removed from training labels."
        ),
    }
    with open(OUTPUT_DIR / "validation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Validation summary saved → outputs/validation_summary.json")


if __name__ == "__main__":
    train()
