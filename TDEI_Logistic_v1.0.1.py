"""
Logistic regression model for flashover prediction
Validation:
  Model 1 : ESDD + NSDD
  Model 2 : kw*ESDD + NSDD
Evaluation:
  - ROC-AUC
  - Accuracy
  - Sensitivity
  - Specificity

Cross-validation:
  - Stratified 5-fold
  - Fold-wise standardization
  - Same (unregularized) logistic regression as manuscript
"""

import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    recall_score,
    confusion_matrix,
    roc_curve,
)

# =====================================================
# 1. Load data
# =====================================================

df = pd.read_csv("TDEI_Dataset_v1.0.1.csv")
if "kwESDD" not in df.columns:
    if ("kw" in df.columns) and ("ESDD" in df.columns):
        df["kwESDD"] = df["kw"] * df["ESDD"]
    else:
        raise ValueError(
            "kwESDD not found and cannot be generated."
        )
y = df["FO"].values

# =====================================================
# 2. Helper
# =====================================================

def calc_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    auc = roc_auc_score(y_true, y_prob)
    acc = accuracy_score(y_true, y_pred)
    sen = recall_score(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred
    ).ravel()
    spe = tn / (tn + fp)
    return auc, acc, sen, spe

# =====================================================
# 3. Full-data model (Proposed)
# =====================================================

X_full_raw = df[["kwESDD", "NSDD"]]
scaler_full = StandardScaler()
X_full_std = scaler_full.fit_transform(
    X_full_raw
)
X_full_sm = sm.add_constant(
    X_full_std
)
result_full = sm.Logit(
    y,
    X_full_sm
).fit(
    disp=False
)
if not result_full.mle_retvals.get(
    "converged",
    False
):
    raise RuntimeError(
        "Full-data model did not converge."
    )
print("\n===================================")
print("FULL MODEL (PROPOSED)")
print("===================================")
print(result_full.summary())
X1_mean, X2_mean = scaler_full.mean_
X1_std, X2_std = scaler_full.scale_
a = result_full.params[1]
b = result_full.params[2]
d = result_full.params[0]
A = a / X1_std
B = b / X2_std
D = d - a * X1_mean / X1_std - b * X2_mean / X2_std
print("\nTransformed coefficients")
print(f"A = {A:.6f}")
print(f"B = {B:.6f}")
print(f"D = {D:.6f}")

# =====================================================
# Apparent AUC
# =====================================================

y_prob_full = result_full.predict(
    X_full_sm
)
auc_full = roc_auc_score(
    y,
    y_prob_full
)
print(
    f"\nApparent AUC = {auc_full:.4f}"
)

# =====================================================
# 4. Cross-validation
# =====================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
def run_cv(feature_cols, model_name):
    auc_list = []
    acc_list = []
    sen_list = []
    spe_list = []
    fold_report = []
    print("\n")
    print("=" * 60)
    print(model_name)
    print("=" * 60)
    for fold, (
        train_idx,
        test_idx
    ) in enumerate(
        cv.split(df, y),
        start=1
    ):
        train = df.iloc[train_idx]
        test = df.iloc[test_idx]
        scaler = StandardScaler()
        X_train = scaler.fit_transform(
            train[feature_cols]
        )
        X_test = scaler.transform(
            test[feature_cols]
        )
        X_train = sm.add_constant(
            X_train
        )
        X_test = sm.add_constant(
            X_test,
            has_constant="add"
        )
        converged = False
        warning_msg = ""
        success = False
        try:
            with warnings.catch_warnings(
                record=True
            ) as w:
                warnings.simplefilter(
                    "always"
                )
                res = sm.Logit(
                    train["FO"],
                    X_train
                ).fit(
                    disp=False,
                    maxiter=100
                )
                converged = (
                    res.mle_retvals.get(
                        "converged",
                        False
                    )
                )
                if len(w) > 0:
                    warning_msg = "; ".join(
                        [
                            str(x.message)
                            for x in w
                        ]
                    )
                if not converged:
                    raise RuntimeError(
                        "Logistic regression did not converge."
                    )
                y_prob = res.predict(
                    X_test
                )
                auc, acc, sen, spe = (
                    calc_metrics(
                        test["FO"],
                        y_prob
                    )
                )
                auc_list.append(auc)
                acc_list.append(acc)
                sen_list.append(sen)
                spe_list.append(spe)
                success = True
                print(
                    f"Fold {fold}: "
                    f"AUC={auc:.3f}, "
                    f"Converged={converged}"
                )
        except Exception as e:
            warning_msg = "; ".join(
                msg
                for msg in [
                    warning_msg,
                    str(e)
                ]
                if msg
            )
            print(
                f"Fold {fold}: FAILED"
            )
            print(
                f"  {warning_msg}"
            )
        fold_report.append({
            "Fold": fold,
            "Success": success,
            "Converged": converged,
            "Warning": warning_msg
        })
    report_df = pd.DataFrame(
        fold_report
    )
    print("\nFold Summary")
    print(report_df)
    all_success = (
        report_df["Success"].all()
    )
    all_converged = (
        report_df["Converged"].all()
    )
    if all_success and all_converged:
        print("\nPerformance")
        print(
            f"AUC         = "
            f"{np.mean(auc_list):.3f}"
            f" ± "
            f"{np.std(auc_list):.3f}"
        )
        print(
            f"Accuracy    = "
            f"{np.mean(acc_list):.3f}"
            f" ± "
            f"{np.std(acc_list):.3f}"
        )
        print(
            f"Sensitivity = "
            f"{np.mean(sen_list):.3f}"
            f" ± "
            f"{np.std(sen_list):.3f}"
        )
        print(
            f"Specificity = "
            f"{np.mean(spe_list):.3f}"
            f" ± "
            f"{np.std(spe_list):.3f}"
        )
    else:
        print(
            "\nCV incomplete: one or more folds "
            "failed or did not converge."
        )
        print(
            "Summary metrics not reported."
        )
    report_df.to_csv(
        f"{model_name.replace(' ', '_')}_cv_diagnostics.csv",
        index=False
    )
    return report_df

# =====================================================
# Conventional
# =====================================================

report_conv = run_cv(
    ["ESDD", "NSDD"],
    "Conventional model"
)

# =====================================================
# Proposed
# =====================================================

report_prop = run_cv(
    ["kwESDD", "NSDD"],
    "Proposed model"
)

# =====================================================
# 5. ROC
# =====================================================

fpr, tpr, _ = roc_curve(
    y,
    y_prob_full
)
plt.figure(
    figsize=(5, 5)
)
plt.plot(
    fpr,
    tpr,
    lw=2,
    label=f"AUC = {auc_full:.3f}"
)
plt.plot(
    [0, 1],
    [0, 1],
    "--",
    color="gray"
)
plt.xlabel(
    "False Positive Rate"
)
plt.ylabel(
    "True Positive Rate"
)
plt.legend()
plt.tight_layout()
plt.show()

# =====================================================
# 6. Contour
# =====================================================

ESDD_vals = np.linspace(
    0,
    0.20,
    200
)
NSDD_vals = np.linspace(
    0,
    1.50,
    200
)
E, N = np.meshgrid(
    ESDD_vals,
    NSDD_vals
)
k_w_list = [
    1800,
    3300,
    6800
]
labels = [
    "(a) kw = 1800",
    "(b) kw = 3300",
    "(c) kw = 6800"
]
fig, axes = plt.subplots(
    1,
    3,
    figsize=(16, 4.5),
    sharey=True,
    layout="constrained"
)
levels = np.linspace(
    0,
    1,
    21
)
for i, kw_val in enumerate(
    k_w_list
):
    ax = axes[i]
    X1_grid = (
        kw_val * E - X1_mean
    ) / X1_std
    X2_grid = (
        N - X2_mean
    ) / X2_std
    Z = 1.0 / (
        1.0 +
        np.exp(
            -(
                a * X1_grid +
                b * X2_grid +
                d
            )
        )
    )
    Z = np.where(
        N > E,
        Z,
        np.nan
    )
    cont = ax.contourf(
        E,
        N,
        Z,
        levels=levels,
        cmap="viridis"
    )
    ax.set_xlim(0, 0.20)
    ax.set_ylim(0, 1.50)
    ax.set_title(
        labels[i]
    )
    ax.set_xlabel(
        "ESDD (mg/cm²)"
    )
    if i == 0:
        ax.set_ylabel(
            "NSDD (mg/cm²)"
        )
cbar = fig.colorbar(
    cont,
    ax=axes,
    fraction=0.025,
    pad=0.04
)
cbar.set_label(
    "Flashover probability"
)
plt.show()