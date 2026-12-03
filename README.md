# Micro–Macro Framework: From Dust Wettability to Insulation Performance in Railway Tunnels

Dataset and Python scripts accompanying the manuscript by Taniguchi et al.

## Files

- `TDEI_Dataset_v1.0.1.csv`: Logistic-regression dataset containing 117 observations, including 16 flashover events.
- `TDEI_Logistic_v1.0.1.py`: Unregularized logistic regression, ROC analysis, stratified five-fold cross-validation, and flashover-probability contour plots.
- `TDEI_Supplementary_Validation_v1.0.1.py`: Supplementary L2-regularized five-fold cross-validation (C = 1.0).

## Variables

| Variable | Description |
|---|---|
| Powder | Pollution material |
| No | Observation ID |
| KN/E | Nominal NSDD/ESDD ratio |
| ESDD | Equivalent salt deposit density (mg/cm²) |
| NSDD | Non-soluble deposit density (mg/cm²) |
| kw | Effective wettability parameter (mA·cm²/mg) |
| FO | Operationally defined flashover occurrence (0 = no, 1 = yes) |
| Imax | Peak leakage current (mA); “FO” denotes flashover |
| Insulator_ID | Physical insulator used in the test (SK-1 to SK-4) |
| Test_Run | Chronological run identifier within the dataset (1–117) |

ESDD and NSDD are rounded to three and two decimal places, respectively, as used in the reported analyses. The two unpolluted observations have blank Powder and KN/E fields.

Imax, Insulator_ID, and Test_Run are not used as predictors in the logistic-regression analyses.

## Usage

Requires Python, NumPy, pandas, SciPy, statsmodels, scikit-learn, and Matplotlib.

Run the following commands from the directory containing the CSV and scripts:

    python TDEI_Logistic_v1.0.1.py
    python TDEI_Supplementary_Validation_v1.0.1.py

## Validation Notes

Each observation represents a single test run. Test_Run numbers the observations chronologically according to the original test date and MEM file number. The CSV retains the original No ordering.

Cross-validation was performed at the observation level without grouping by physical insulator or nominal pollution condition.

Both scripts use stratified five-fold cross-validation with identical splits (random_state = 42) and training-fold standardization. Observations are not grouped by physical insulator or nominal pollution condition.

The main script evaluates unregularized logistic regression; the supplementary script evaluates L2-regularized regression (C = 1.0). Complete separation occurred in one training fold of the unregularized proposed model, for which no aggregate cross-validation score is reported.

Both analyses use fixed kw values and do not assess uncertainty in kw estimation. The L2 results provide internal, descriptive validation and do not establish predictive superiority or the stability of the unregularized coefficient estimates.

## Terms of Use

The dataset and Python scripts may be used, copied, and modified solely for non-commercial academic research and teaching.

Please cite the accompanying manuscript when using these materials.

Commercial use, redistribution, or use for other purposes requires prior written permission from the copyright holder.