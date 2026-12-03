"""
Supplementary robustness assessment
L2-regularized logistic regression

Model A:
    ESDD + NSDD

Model B:
    kwESDD + NSDD

Evaluation:
    - AUC
    - Accuracy
    - Sensitivity
    - Specificity

Cross-validation:
    Stratified 5-fold
"""

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    recall_score,
    confusion_matrix
)

# =====================================================
# Load data
# =====================================================

df = pd.read_csv("TDEI_Dataset_v1.0.1.csv")

if "kwESDD" not in df.columns:

    df["kwESDD"] = (
        df["kw"] *
        df["ESDD"]
    )

X_conv = df[
    ["ESDD", "NSDD"]
].values

X_prop = df[
    ["kwESDD", "NSDD"]
].values

y = df["FO"].values

# =====================================================
# Helper
# =====================================================

def evaluate_model(
    X,
    y,
    model_name
):

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    auc_scores = []
    acc_scores = []
    sen_scores = []
    spe_scores = []

    rows = []

    for fold, (
        train_idx,
        test_idx
    ) in enumerate(
        cv.split(X, y),
        start=1
    ):

        X_train = X[train_idx]
        X_test = X[test_idx]

        y_train = y[train_idx]
        y_test = y[test_idx]

        pipe = Pipeline([
            (
                "scaler",
                StandardScaler()
            ),
            (
                "model",
                LogisticRegression(
                    penalty="l2",
                    C=1.0,
                    solver="lbfgs",
                    max_iter=1000,
                    random_state=42
                )
            )
        ])

        pipe.fit(
            X_train,
            y_train
        )

        y_prob = pipe.predict_proba(
            X_test
        )[:, 1]

        y_pred = (
            y_prob >= 0.5
        ).astype(int)

        auc = roc_auc_score(
            y_test,
            y_prob
        )

        acc = accuracy_score(
            y_test,
            y_pred
        )

        sen = recall_score(
            y_test,
            y_pred
        )

        tn, fp, fn, tp = (
            confusion_matrix(
                y_test,
                y_pred
            ).ravel()
        )

        spe = tn / (
            tn + fp
        )

        auc_scores.append(auc)
        acc_scores.append(acc)
        sen_scores.append(sen)
        spe_scores.append(spe)

        rows.append([
            model_name,
            fold,
            len(train_idx),
            int(np.sum(y_train)),
            len(test_idx),
            int(np.sum(y_test)),
            auc,
            acc,
            sen,
            spe,
            tp,
            tn,
            fp,
            fn
        ])

    summary = pd.DataFrame({
        "Model": [model_name],
        "AUC_mean": [np.mean(auc_scores)],
        "AUC_sd": [np.std(auc_scores)],
        "ACC_mean": [np.mean(acc_scores)],
        "ACC_sd": [np.std(acc_scores)],
        "SEN_mean": [np.mean(sen_scores)],
        "SEN_sd": [np.std(sen_scores)],
        "SPE_mean": [np.mean(spe_scores)],
        "SPE_sd": [np.std(spe_scores)]
    })

    details = pd.DataFrame(
        rows,
        columns=[
            "Model",
            "Fold",
            "Train_N",
            "Train_FO",
            "Test_N",
            "Test_FO",
            "AUC",
            "Accuracy",
            "Sensitivity",
            "Specificity",
            "TP",
            "TN",
            "FP",
            "FN"
        ]
    )

    return summary, details


# =====================================================
# Conventional model
# =====================================================

summary_conv, detail_conv = (
    evaluate_model(
        X_conv,
        y,
        "Conventional"
    )
)

# =====================================================
# Proposed model
# =====================================================

summary_prop, detail_prop = (
    evaluate_model(
        X_prop,
        y,
        "Proposed"
    )
)

# =====================================================
# Output
# =====================================================

summary_all = pd.concat(
    [
        summary_conv,
        summary_prop
    ],
    ignore_index=True
)

detail_all = pd.concat(
    [
        detail_conv,
        detail_prop
    ],
    ignore_index=True
)

print("\n===== SUMMARY =====")
print(summary_all)

print("\n===== DETAILS =====")
print(detail_all)

summary_all.to_csv(
    "L2_validation_summary.csv",
    index=False
)

detail_all.to_csv(
    "L2_validation_details.csv",
    index=False
)