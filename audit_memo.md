# Audit Memo — Yogyank Entitlement Score Training Script

**Reviewer:** Senior ML Engineer
**Script audited:** `broken_yogyank_training.py`
**Dataset:** `farmer_scoring_sample_yogyank_round1.csv`
**Status:** BLOCKED — Not production-ready

---

## What Was Dangerous — Summary

The reported validation R2 in the broken script **cannot be trusted** for two
reasons:
1. `defaulted_in_next_12_months` was included as a feature. This column encodes
   future outcomes unknown at scoring time. The model was effectively "seeing
   the answer" during training, inflating R2 artificially.
2. The -150 PM Kisan penalty was applied to the training target before the
   split, meaning both train and test sets used a policy-adjusted target. The
   validation score measures how well the model learnt to mimic a policy rule,
   not how well it generalises to real farmer data.

Any R2 reported from that script is meaningless for production planning.

---

## What Was Changed and Why

| Change | Improves |
|--------|----------|
| Removed `defaulted_in_next_12_months` | Leakage control |
| Removed -150 label mutation | Model/policy separation |
| OrdinalEncoder in ColumnTransformer | Preprocessing correctness, reproducibility |
| SimpleImputer in Pipeline | Preprocessing boundary — fit on train only |
| Full Pipeline saved as PKL | Reproducibility, inference safety |
| 5-fold CV + hold-out | Validation reliability |
| feature_list.json + validation_summary.json | Audit trail, explainability |
| artifacts/ folder with schema and version metadata | Reproducibility, versioning |

---

## What Limitations Remain

**One thing I would not trust yet:**
The validation split is random, not temporal. The dataset spans 2022–2024, and
if Yogyank will score farmers in 2025, a model trained and tested on a random
mix of all years has not been tested on a realistic future-scoring scenario.
The R2 of 0.6987 is indicative, not a deployment-readiness signal.

**One thing I would improve with more time:**
A time-based split — train on 2022–2023, test on 2024 — to simulate real
deployment conditions. I would also add SHAP values to explain individual
predictions, which is important for an auditable scoring engine like Yogyank.

---

### ISSUE-01 — Future-Information Leakage (CRITICAL)

**Location:** `features` list, line ~24
**Column:** `defaulted_in_next_12_months`

**Description:** This column records whether a farmer defaulted in the **12
months after application**. At inference time (when scoring a new applicant),
this value does not yet exist. Including it as a feature causes the model to
learn from the future, producing artificially inflated validation scores with
zero real-world applicability.

**Risk:** Model is completely unusable at deployment. Any score generated would
require future knowledge that is not available.

**Fix:** Remove `defaulted_in_next_12_months` from all feature lists.

---

### ISSUE-02 — Policy Logic Baked Into Training Labels (HIGH)

**Location:** Lines ~20–21
```python
df.loc[df["pm_kisan_status"] == "No", "target_entitlement_score"] -= 150
```

**Description:** A business rule (PM Kisan eligibility penalty of -150) is
applied **directly to the training target** before model training. This causes:
1. The model learns to predict the *post-policy-adjustment* score.
2. If the policy changes, the model must be fully retrained.
3. `pm_kisan_status` is then also used as a feature, creating a circularity —
   the model learns to predict a target that it partially defines.
4. The modification mutates the loaded DataFrame, corrupting all downstream
   analysis.

**Risk:** Model and policy are tightly coupled. Any policy change triggers a
full retraining. The model's predictions are not interpretable as ground-truth
entitlement values.

**Fix:** Remove the in-place target mutation. Policy adjustments (e.g., PM
Kisan penalty) must be applied as a **post-prediction scoring layer**, separate
from the model.

---

### ISSUE-03 — LabelEncoder Reuse Across Columns (HIGH)

**Location:** Lines ~33–36
```python
encoder = LabelEncoder()
X["crop_type"] = encoder.fit_transform(X["crop_type"])
X["pm_kisan_status"] = encoder.fit_transform(X["pm_kisan_status"])
```

**Description:** A single `LabelEncoder` instance is re-fitted on each column
in sequence. The encoder's internal state is overwritten each time, so only the
last column's mapping is retained. This means:
- `crop_type`'s mapping is lost and cannot be reused at inference.
- `pm_kisan_status`'s mapping overwrites it.
- The encoder object saved alongside the model is meaningless.

Additionally, `LabelEncoder` is designed for **targets**, not features. For
features, `OrdinalEncoder` (which handles multiple columns and `unknown`
categories) is appropriate.

**Risk:** Inference on new data will silently produce wrong encodings or crash
on unseen categories.

**Fix:** Use `OrdinalEncoder` inside a `ColumnTransformer` / sklearn `Pipeline`
so the fit state is properly stored and reused.

---

### ISSUE-04 — No Missing Value Handling (HIGH)

**Location:** Entire script

**Description:** The dataset has missing values in `rainfall_deviation_pct`,
`ndvi_score`, and other columns (visible as blank cells in the CSV). The script
passes the raw DataFrame directly to XGBoost without any imputation. While
XGBoost can handle NaNs internally, this means:
- No explicit imputation strategy is documented or version-controlled.
- Other model classes would crash.
- Imputation statistics (median/mode) are not computed on training data and
  applied consistently at inference.

**Risk:** Undocumented, irreproducible missing-value behaviour. Silent failures
if the model is swapped.

**Fix:** Add explicit `SimpleImputer` steps (median for numeric, most-frequent
for categorical) inside a `Pipeline`.

---

### ISSUE-05 — Single Train/Test Split as Sole Validation (MEDIUM)

**Location:** Lines ~38–42

**Description:** Validation is performed on a single 80/20 split. With ~1,800
rows, a single split gives a noisy R2 estimate. There is no cross-validation to
assess variance, and the comment "Wow!" suggests the score was taken at face
value without scrutiny.

**Risk:** Overfitting may not be detected. Reported R2 does not represent
generalisation reliably.

**Fix:** Add 5-fold cross-validation on the training set. Keep the hold-out
set strictly separate and evaluate only once at the end.

---

### ISSUE-06 — Only the Model Object Is Saved, Not the Full Pipeline (MEDIUM)

**Location:** Line ~54
```python
joblib.dump(model, "xgboost_baseline.pkl")
```

**Description:** Only the raw `XGBRegressor` is persisted. The encoding and
imputation steps are not saved. At inference time, a caller would need to
manually re-apply the same preprocessing — and since preprocessing is not
version-controlled, this is practically impossible to do reliably.

**Risk:** Inference pipeline cannot be reconstructed from the saved artifact.

**Fix:** Save the complete `sklearn.Pipeline` (preprocessor + model) as a
single artifact.

---

### ISSUE-07 — No Feature List or Validation Summary Persisted (MEDIUM)

**Location:** Entire script

**Description:** There is no record of which features were used, what the
evaluation metrics were, or which columns were excluded. This makes the
experiment non-reproducible and audit-unfriendly.

**Risk:** Cannot reproduce or audit the training run. No audit trail for
regulatory or business review.

**Fix:** Save `feature_list.json` and `validation_summary.json` alongside the
model artifact.

---

## Dataset Schema Observations

| Column | Type | Risk Flag |
|--------|------|-----------|
| `farmer_id` | Identifier | Drop — no predictive value, can cause row-level leakage |
| `application_year` | Time proxy | Exclude or treat carefully — may introduce temporal leakage if train/test aren't time-split |
| `defaulted_in_next_12_months` | Future label | **CRITICAL LEAKAGE** — must be excluded from features |
| `target_entitlement_score` | Target | Never use as feature |
| `rainfall_deviation_pct` | Numeric | ~15% missing — requires imputation |
| `ndvi_score` | Numeric | ~20% missing — requires imputation |
| `pm_kisan_status` | Categorical | Safe as feature; NOT safe as a target modifier |

---

## Summary Risk Table

| # | Issue | Severity | Status in Fixed Script |
|---|-------|----------|------------------------|
| 01 | Future-information leakage (`defaulted_in_next_12_months`) | CRITICAL | Removed |
| 02 | Policy logic baked into training labels | HIGH | Removed — applied post-prediction |
| 03 | LabelEncoder reuse / wrong encoder type | HIGH | Replaced with OrdinalEncoder in Pipeline |
| 04 | No missing value handling | HIGH | SimpleImputer added in Pipeline |
| 05 | Single split only, no cross-validation | MEDIUM | 5-fold CV added |
| 06 | Only model saved, not full pipeline | MEDIUM | Full Pipeline serialised |
| 07 | No feature list / validation summary | MEDIUM | Both JSON artifacts saved |
