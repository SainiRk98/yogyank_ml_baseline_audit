# Yogyank Farmer Entitlement Score — Baseline ML Pipeline

## Session Info

| | |
|---|---|
| **Start time (IST)** | 7:00 PM |
| **End time (IST)** | 8:00 PM |
| **Total time spent** | ~60 minutes |

---

## Overview

This repository contains a **corrected baseline training pipeline** for the
Yogyank farmer entitlement scoring system. The original draft script
(`broken_yogyank_training.py`) was audited and found to contain critical ML
engineering flaws. This README documents the corrected approach.

---

## Files

| File | Description |
|------|-------------|
| `broken_yogyank_training.py` | Original draft — **do not use in production** |
| `fixed_yogyank_training.py` | Corrected baseline pipeline |
| `farmer_scoring_sample_yogyank_round1.csv` | Training dataset |
| `audit_memo.md` | Line-by-line audit of the broken script |
| `LLM_NOTES.md` | Notes on assumptions, limitations, and LLM usage |
| `outputs/xgboost_pipeline.pkl` | Serialised full pipeline (created after training) |
| `outputs/feature_list.json` | Features used in training (created after training) |
| `outputs/validation_summary.json` | CV and hold-out metrics (created after training) |

---

## Setup

```bash
pip install pandas scikit-learn xgboost joblib numpy
```

Python 3.9+ recommended.

---

## Running the Fixed Script

```bash
python fixed_yogyank_training.py
```

Outputs will be written to `outputs/`.

---

## Key Design Decisions

### What was removed vs. the broken script

| Removed | Reason |
|---------|--------|
| `defaulted_in_next_12_months` as a feature | Future-information leakage |
| `-150` penalty applied to training labels | Policy/model coupling |
| `LabelEncoder` (single shared instance) | Wrong tool, loses fit state |
| Raw model-only `joblib.dump` | Incomplete artifact |

### What was added

| Added | Reason |
|-------|--------|
| `sklearn.Pipeline` (preprocessor + model) | Reproducible, inference-safe |
| `SimpleImputer` (median / most_frequent) | Handles ~15–20% missing values |
| `OrdinalEncoder` with `handle_unknown` | Safe at inference on unseen categories |
| 5-fold cross-validation | More reliable generalisation estimate |
| `feature_list.json` | Audit trail |
| `validation_summary.json` | Audit trail |

---

## Feature Set

**Numeric (6):** `land_area_acres`, `historical_repayment_score`,
`annual_income_inr`, `liability_ratio_pct`, `rainfall_deviation_pct`,
`ndvi_score`

**Categorical (7):** `district`, `crop_type`, `pm_kisan_status`,
`irrigation_type`, `land_ownership`, `soil_type`, `sales_channel`

**Excluded:**
- `defaulted_in_next_12_months` — future label, not available at inference
- `farmer_id` — identifier, no predictive signal
- `application_year` — temporal proxy; time-based splitting not possible
  without knowing deployment window

---

## Policy Adjustment (Post-Prediction Layer)

The original script applied a -150 penalty to the target score for farmers
where `pm_kisan_status == "No"`. This is a **business policy rule**, not a
statistical relationship to be learnt by the model.

The correct architecture is:

```
raw_score = pipeline.predict(X)
adjusted_score = apply_policy_rules(raw_score, farmer_metadata)
```

The `apply_policy_rules` function lives in business logic, not in the ML
model. This way, policy changes do not require model retraining.

---

## What Was Completed vs Skipped

### Completed
- Full audit of `broken_yogyank_training.py` — all 7 issues found and documented
- `fixed_yogyank_training.py` with Pipeline, imputation, CV, artifact saving
- `audit_memo.md` with issue catalogue and risk ratings
- `LLM_NOTES.md` with AI tool disclosure
- `outputs/` folder with pipeline, feature list, and validation summary
- `artifacts/` folder with schema contract and version metadata

### Skipped Due to Time
- Temporal train/test split (2022–2023 train, 2024 test) — deployment window unknown
- SHAP / explainability values — would require additional library and time
- Fairness analysis across district and land-ownership strata
- Input validation / schema enforcement at inference time
- `requirements.txt` with pinned library versions

---

## Validation Approach and Trust Level

**Approach:** 5-fold cross-validation on the training set (4,000 rows), followed
by a single hold-out evaluation on 1,000 unseen rows. Random split, not temporal.

**Actual results:**

| Metric | CV (5-fold) | Hold-out |
|--------|-------------|----------|
| R2 | 0.7076 ± 0.0191 | 0.6987 |
| MAE | — | 44.97 |
| RMSE | — | 56.47 |

**Do I trust this result?**
Partially. The CV R2 and hold-out R2 are very close (0.7076 vs 0.6987), which
means the model is not overfitting — that part I trust. However, because the
split is random and not time-based, this does not simulate real deployment
where future farmers are scored. If the model will score 2025 applicants, a
temporal split would be a more honest test. Treat this R2 as a reasonable
baseline signal, not a production-readiness guarantee.

---

## Assumptions About Feature Availability

| Feature | Available at scoring time? | Assumption |
|---------|---------------------------|------------|
| `land_area_acres` | Yes | Known at application |
| `historical_repayment_score` | Yes | Pre-computed from history |
| `annual_income_inr` | Yes | Declared at application |
| `liability_ratio_pct` | Yes | Computed from declared liabilities |
| `rainfall_deviation_pct` | Yes | Historical/seasonal data |
| `ndvi_score` | Yes | Satellite data, available pre-scoring |
| `district`, `crop_type` etc. | Yes | Declared at application |
| `defaulted_in_next_12_months` | **NO** | Future information — excluded |
| `application_year` | Yes but risky | Temporal proxy — excluded |
| `farmer_id` | Yes | Identifier only — excluded |

---

## Validation Caveats

1. **Random split, not temporal:** Dataset spans 2022–2024. A time-based split
   would better simulate deployment. Not done — deployment window unknown.
2. **Target provenance unknown:** If `target_entitlement_score` was generated
   by a rule system using these same features, the model is learning to mimic
   that system, not ground truth.
3. **No fairness analysis:** District-level or land-ownership disparities not assessed.
4. **Missing value rate:** `rainfall_deviation_pct` and `ndvi_score` have ~15–20%
   missing values. Median imputation is assumed acceptable — not verified.
