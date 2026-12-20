# Model Evaluation Report

- **Status:** `trained`
- **Selected model:** **Logistic Regression** (`logistic_regression-india-v1-2026-12-20`)
- **Split strategy:** `event_grouped_spatial_holdout` (zero event leakage)
- **Total verified samples:** 13117 (flood=1: 4904, confirmed dry=0: 8213)
- **Train / Val / Test:** 7952 / 2366 / 2799
- **States covered:** Andhra Pradesh, Assam, Bihar, Gujarat, Karnataka, Kerala, Maharashtra, Odisha, Punjab, Tamil Nadu, Telangana, Uttar Pradesh, West Bengal
- **Calibrated risk thresholds:** Moderate ≥ 0.227, High ≥ 0.35, Very High ≥ 0.78

## Test Holdout Metrics (Threshold = 0.50)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | FNR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.6902 | 0.7067 | 0.3423 | 0.4612 | 0.821 | 0.6553 | 0.0898 | 0.6577 |
| Random Forest | 0.6342 | 0.7344 | 0.0867 | 0.1551 | 0.873 | 0.7334 | 0.0198 | 0.9133 |
| Gradient Boosting | 0.6184 | 0.5909 | 0.0480 | 0.0887 | 0.8386 | 0.6657 | 0.0210 | 0.9520 |
| XGBoost | 0.6338 | 0.6545 | 0.1153 | 0.1961 | 0.8247 | 0.6479 | 0.0385 | 0.8847 |

## Feature Importance (Best Model)

| Feature | Normalized Importance |
|---|---:|
| land_cover | 0.8402 |
| slope | 0.1065 |
| elevation | 0.0233 |
| river_distance | 0.0210 |
| rainfall | 0.0090 |
