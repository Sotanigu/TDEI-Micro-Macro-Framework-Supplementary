***# Micro–Macro Framework: From Dust Wettability to Insulation Performance in Railway Tunnels***

Dataset and Python scripts accompanying the manuscript by Taniguchi et al.



***## Files***

\- `TDEI\_Dataset.csv`: Logistic-regression dataset containing 117 observations, including 16 flashover events.

\- `TDEI\_Logistic\_revised.py`: Unregularized logistic regression, ROC analysis, stratified five-fold cross-validation, and flashover-probability contour plots.

\- `TDEI\_Supplementary\_Validation\_added.py`: Supplementary L2-regularized five-fold cross-validation (C = 1.0).



***## Variables***

| Variable | Description                                         |

|----------|-----------------------------------------------------|

|   Powder | Pollution material                                  |

|    No    | Observation ID                                      |

|   KN/E   | Nominal NSDD/ESDD ratio                             |

|   ESDD   | Equivalent salt deposit density (mg/cm²)            |

|   NSDD   | Non-soluble deposit density (mg/cm²)                |

|    kw    | Effective wettability parameter (mA·cm²/mg)         |

|    FO    | Flashover occurrence: 0 = no, 1 = yes               |

|   Imax   | Peak leakage current (mA); “FO” denotes flashover |



ESDD and NSDD are rounded to three and two decimal places, respectively, as used in the reported analyses. The two unpolluted observations have blank Powder and KN/E fields. Imax is not used in the logistic-regression analyses.



***## Usage***

Requires Python, NumPy, pandas, SciPy, statsmodels, scikit-learn, and Matplotlib.



Run the following commands from the directory containing the CSV and scripts:

&#x20;   python TDEI\_Logistic\_revised.py

&#x20;   python TDEI\_Supplementary\_Validation\_added.py



***## Notes***

Both scripts use stratified five-fold cross-validation with the same splits (random\_state = 42) and training-fold standardization.



The unregularized proposed model exhibits complete separation in one training fold, preventing finite maximum-likelihood estimation. No aggregate cross-validation score is reported for this model.



Both validation analyses use fixed kw values and do not assess uncertainty in kw estimation. Supplementary L2 validation does not establish the stability of the unregularized coefficient estimates.



***## Terms of Use***

The dataset and Python scripts may be used, copied, and modified solely for non-commercial academic research and teaching.



Please cite the accompanying manuscript when using these materials.



Commercial use, redistribution, or use for other purposes requires prior written permission from the copyright holder.

