# Diabetes prediction with ROC-AUC and MCC: Random Forest vs XGBoost

Random Forest and XGBoost on the assignment spreadsheet with mean
imputation. The headline metrics are **ROC-AUC**, which measures ranking
quality across all thresholds, and **MCC**, a balanced single-number
summary of the confusion matrix. PR-AUC, recall, precision, F1, F2,
balanced accuracy, accuracy and TN/FP/FN/TP counts are also reported.

## Run

```bash
pip install -r requirements.txt
python3 main.py
```

The data is read from `../data/MLNN_assignment_data_2026A.xlsx`. A run
takes about 85 seconds on a laptop CPU and writes `results_summary.json`
plus 8 PNG figures (300 DPI, `crest`) to `figures/`. Two consecutive
runs gave byte-identical files and printed no warnings.

## Steps

1. **Recovery.** The blank first row is skipped and headers are
   stripped. 722 text cells are converted: 396 feature cells (quotes,
   units, comma decimals, "zero") and 326 outcome cells in 10 spellings,
   mapped to 0/1. 157 missing markers become NaN. Unknown text stops the
   run.
2. **Deduplication.** 8 exact duplicates are dropped (776 to 768, 500
   negative and 268 positive) before splitting, and the script asserts
   none remain.
3. **EDA.** The charts come from a masked descriptive copy (biological
   zeros and the ages -25 and 500 hidden) that never reaches a model.
4. **Splits.** Stratified 85/15 (652/116) and 65/35 (499/269),
   `random_state=99`. No test row is also in training.
5. **Pipeline.** Each step is fitted on training rows or CV training
   folds only, and the clinical names `Pregnancies` to `Age` are kept
   through it:
   - `BioZeroAgeMasker`: zeros in Glucose, BloodPressure,
     SkinThickness, Insulin and BMI, and ages outside 18 to 100, become
     NaN.
   - `SimpleImputer(strategy="mean")`.
   - `RandomForestClassifier` or `XGBClassifier`.
6. **Imputation sensitivity check (training rows only).** Within
   `StratifiedKFold(5, shuffle=True, random_state=99)` on each outer
   training set, default RF and XGBoost are scored with three
   preprocessing variants:
   - `SimpleImputer(mean)`;
   - `SimpleImputer(median)` + `RobustScaler`;
   - `SimpleImputer(median)` + `QuantileTransformer(n_quantiles=200,
     output_distribution="normal")`. The quantile count stays below
     the smallest CV training fold, which is about 399 rows.

   The JSON stores, under `imputation_sensitivity_train_cv`:
   - the mean and standard deviation of ROC-AUC, MCC and PR-AUC;
   - differences against the mean variant;
   - training skewness and the mean-minus-median gap of each feature.

   The outer test rows are never used here. Tree models split on
   thresholds, so per-feature rescaling changes little by itself. The
   differences mostly reflect mean versus median filling.
7. **Tuning.** `GridSearchCV(scoring="roc_auc", n_jobs=1)` over the same
   5-fold scheme, with MCC, PR-AUC, recall and F1 also recorded:
   - Random Forest: 24 candidates (120 fits), `n_estimators` {300,
     600}, `max_depth` {5, 8, None}, `min_samples_leaf` {1, 4},
     `max_features` {sqrt, 0.5}.
   - XGBoost: 16 candidates (80 fits), `n_estimators` {150, 350},
     `max_depth` {2, 4}, `learning_rate` {0.03, 0.1},
     `min_child_weight` {1, 5}, `subsample` 0.8, `colsample_bytree`
     0.8.

   The JSON records:
   - the winning candidate's `best_index_`;
   - its 5-fold means, standard deviations and per-fold ROC-AUC and
     MCC;
   - refit training scores and CV-minus-test gaps.
8. **Diagnostics.**
   - Paired confusion matrices.
   - Train and inner-validation curves on a stratified hold-out from the
     training rows: XGBoost log-loss by round, and Random Forest train,
     validation and out-of-bag ROC-AUC plus validation MCC by tree
     count.
   - Named built-in importance and test permutation importance (ROC-AUC
     drop).
   - TN/FP/FN/TP means of masked, not imputed, test values, each with
     its non-NaN denominator.

## Figures

| File | Content |
|---|---|
| `eda_1_horizontal_class_bar.png` | Class counts and shares for the 768 rows and each train/test partition |
| `eda_2_kde_median_lines.png` | KDE of all 8 features by outcome, with class medians |
| `eda_3_spearman_heatmap.png` | Spearman correlation |
| `eda_4_recovery_count_bar.png` | Per-column recovered text cells vs raw missing tokens |
| `confusion_tuned_paired.png` | Tuned RF and XGBoost, both splits |
| `convergence_train_validation.png` | XGBoost log-loss and RF score curves |
| `feature_importance_85_15.png`, `feature_importance_65_35.png` | Built-in and permutation importance |
