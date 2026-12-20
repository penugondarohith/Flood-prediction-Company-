# Model Evaluation Report

- **Status:** `trained`
- **Selected model:** **Logistic Regression** (`logistic_regression-india-v1-2026-12-20`)
- **Split strategy:** `event_grouped_spatial_holdout` (zero event leakage)
- **Total verified samples:** 5817 (flood=1: 2418, confirmed dry=0: 3399)
- **Train / Val / Test:** 3453 / 1080 / 1284
- **States covered:** Andhra Pradesh, Assam, Bihar, Gujarat, Karnataka, Kerala, Maharashtra, Odisha, Punjab, Tamil Nadu, Telangana, Uttar Pradesh, West Bengal
- **Calibrated risk thresholds:** Moderate ≥ 0.227, High ≥ 0.35, Very High ≥ 0.78

## Test Holdout Metrics (Threshold = 0.50)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | FNR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.6425 | 0.5541 | 0.2645 | 0.3580 | 0.7476 | 0.554 | 0.1288 | 0.7355 |
| Random Forest | 0.6534 | 0.7191 | 0.1322 | 0.2234 | 0.8325 | 0.6809 | 0.0312 | 0.8678 |
| Gradient Boosting | 0.6417 | 0.6364 | 0.1157 | 0.1958 | 0.8054 | 0.6304 | 0.0400 | 0.8843 |
| XGBoost | 0.6301 | 0.5818 | 0.0661 | 0.1187 | 0.8169 | 0.623 | 0.0288 | 0.9339 |

## Feature Importance (Best Model)

| Feature | Normalized Importance |
|---|---:|
| land_cover | 0.8754 |
| slope | 0.0813 |
| river_distance | 0.0233 |
| rainfall | 0.0102 |
| elevation | 0.0097 |
