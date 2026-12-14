# f1-podium-prediction
# Predicting F1 Podium Finishes

Predict, **before the start**, whether a driver will finish in the top 3 (binary classification).

**Data:** [Formula 1 World Championship (Kaggle)](https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020), seasons 2006 to 2024, 7,914 driver-race rows, 17 features. Download the CSVs from Kaggle (not included in this repo).

## Approach
- Only information known before the race (qualifying, recent form, points before the race, team, circuit). No result columns, to avoid data leakage.
- History computed with `cumsum − points` and `shift(1)`.
- Missing qualifying times are MNAR (drivers eliminated earlier), so I kept them as `reached_q2` / `reached_q3` indicators and imputed the rest with the median.
- Time-based split: train 2006–2021, test 2022–2024.
- Everything is in a scikit-learn `Pipeline` (imputation, scaling, one-hot) to prevent leakage.
- Class imbalance (14% podiums): `class_weight` and SMOTE.
- Model choice with time-series cross-validation.

## Results (test set: seasons 2022–2024)
| Model | CV F1 | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| HistGradientBoosting + class_weight | 0.653 | 0.548 | 0.750 | 0.634 | 0.924 |
| Random Forest | 0.638 | 0.669 | 0.583 | 0.623 | 0.937 |
| Logistic Regression | 0.634 | 0.684 | 0.574 | 0.624 | 0.927 |
| Logistic Regression + SMOTE | 0.625 | 0.503 | 0.902 | 0.646 | 0.924 |
| KNN | 0.573 | 0.627 | 0.520 | 0.568 | 0.910 |

Accuracy is misleading here: always predicting "no podium" gives about 85%.
A random split gave F1 = 0.711 versus 0.634 with the time-based split, so it is too optimistic.

## Limits
Only 204 podiums in the test set, no hyperparameter tuning, no weather or strategy data.

## Run it
`pip install -r requirements.txt`, download the CSVs from Kaggle into a folder, set `PATH`, run the notebook.

*University project, built with AI assistance for guidance.*
