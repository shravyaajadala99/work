# MLNN diabetes workflow

## Reproducing the report

Use Python 3.12.16 in a fresh environment. From this folder, run `python -m pip install -r requirements.txt` before running the analysis. This installs the library versions used to reproduce the report, including XGBoost 3.1.2.

`ml_workflow.ipynb` cleans the diabetes worksheet, builds leakage-safe train/validation/test splits,
and compares default and tuned random forest and XGBoost models.

## Run it
```bash
pip install -r requirements.txt
```
Put `MLNN_assignment_data_2026A.xlsx` in `../data/` (relative to the notebook), then run all cells or use `jupyter execute ml_workflow.ipynb`.
A full run takes a few minutes on one core. Everything is written to `outputs/`.

## What it does
1. **Tidy:** quotes, units and decimal commas become numbers; outcome labels become 0/1;
   placeholders (`?`, `missing`, `-999`) become blanks. No rows dropped, nothing filled.
2. **Groups:** identical records share a `record_group` id, and groups are never split across sets.
3. **Splits (seed 557):** 78/22 and 62/38 overlapping train/test partitions. About 20% of each training set is set aside as
   validation groups *before* any tuning; the test groups are untouched until the final scores.
4. **Pipeline (fitted inside every fold):** reject ages outside 18-100 and clinical zeros, iterative
   Bayesian-ridge imputation, robust scaling.
5. **Models:** random forest and XGBoost, default and tuned (25 random settings, 5 stratified group folds,
   fixed class-weight choices, `n_jobs=1`).

## Outputs (`outputs/`)
- `results_summary.json` - per model: test scores, confusion counts, cross-validated AUC, best settings, feature importance, cleaned mistake summary; plus seed and library versions
- `model_scores.csv` - the scores as a flat table
- `heldout_predictions.csv` - every test record with its probability and error type
- `feature_importance.csv` - built-in and permutation importance, all 8 models
- `loss_curves.csv` - fit-group and validation-group log loss
- `search_log.csv` - all 25 settings x 5 folds for each search
- `charts/` - each figure as a PNG and a vector SVG

## Metrics (test groups, threshold 0.5)
precision = TP/(TP+FP), recall = TP/(TP+FN), specificity = TN/(TN+FP), MCC = correlation between
prediction and truth (-1 to 1, robust to class imbalance), log loss = mean cross-entropy of the predicted
probabilities (lower is better). ROC AUC, PR AUC and log loss use probabilities; the rest use the 0.5 cut-off.

## Mistake summaries
"Cleaned" values are the test records after impossible zeros and ages were blanked, but before imputing or
scaling. `null` means blank. Each model lists error counts, median feature values for correct, false-positive
and false-negative records, and its five most confident mistakes of each kind.

## Caveats
- Models are fitted on about 80% of each training set (the rest is the validation block).
- Class-weighted models (`balanced`, `scale_pos_weight=2`) shift predicted probability calibration relative to unweighted fits, which affects their log loss even though both are evaluated with the same log-loss formula on the shared test set.
- Test sets are small (170 and 294 rows); differences of a point or two in AUC are within noise.
