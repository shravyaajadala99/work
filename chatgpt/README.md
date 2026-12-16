# Diabetes classification notebook

## Reproducing the report

Use Python 3.12.16 in a fresh environment. From this folder, run `python -m pip install -r requirements.txt` before running the analysis. This installs the library versions used to reproduce the report, including XGBoost 3.1.2.

Install the packages in requirements.txt, then run `jupyter execute ml_workflow.ipynb` from this folder. The notebook reads the workbook from `../data/`.

## Run details

- Workbook: MLNN_assignment_data_2026A.xlsx; sheet: Data. The first Excel row is blank and row 2 contains headers.
- Rows loaded: 776; exact-match groups: 768; duplicate rows beyond first: 8.
- The blood pressure placeholder -999 is treated as missing on import. Numeric text and binary outcome labels are normalized. Missing entries remain missing until model imputation; duplicates remain in the data.
- Plotting uses a separate copy: age is valid from 18 through 100 inclusive; negative measurements and clinical zeros are missing. The missing-versus-zero chart shows pre-clinical-cleaning values.
- The 78/22 and 62/38 group-preserving partitions use the same workbook and can have overlapping test sets.
- Seed: 557. Within each development set, 38% of groups are held out for inner curves and excluded from tuning. Each search samples 25 settings using five stratified group folds; ROC AUC selects the settings.
- Class weights are fixed: class 0 = 1.0, class 1 = 2.0. Each search and estimator uses one worker.
- Model preprocessing: clinical zeros and ages outside 18 to 100 become missing, then iterative Bayesian ridge imputation and robust scaling are fitted on training data only.
- Selected configurations are refitted on development data before their experiment's test is scored. Test permutation importance is descriptive and can share importance among correlated features.
- Score threshold: 0.5. Scores, confusion counts, feature importance and cleaned mistake summaries are in results_summary.json. Per-experiment plots and CSVs are in ml_outputs; the four exploratory figures are in charts.
