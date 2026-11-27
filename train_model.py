"""Train a random forest to predict employee attrition.

    python train_model.py HR.csv

Writes model.joblib (fitted pipeline + threshold + metadata) and
metrics.json next to this script.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_predict, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

HERE = Path(__file__).resolve().parent
TARGET = "Attrition"
SEED = 42

# No signal: three columns never vary, one is a row identifier.
DROP = ["EmployeeCount", "Over18", "StandardHours", "EmployeeNumber"]


def load(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    df = df.drop(columns=[c for c in DROP if c in df.columns])
    y = (df[TARGET] == "Yes").astype(int)
    X = df.drop(columns=[TARGET])
    return X, y, df


def build_pipeline(X):
    # Detect numerics, treat the rest as categorical. Naming the string
    # dtypes directly is not portable: pandas versions disagree about
    # whether "str" is a valid selector.
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", drop=None), cat)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    # Trees need no scaling, so the numeric columns pass through untouched.
    rf = RandomForestClassifier(random_state=SEED, n_jobs=-1)
    return Pipeline([("pre", pre), ("rf", rf)]), cat, num


def main():
    csv = sys.argv[1] if len(sys.argv) > 1 else str(HERE / "HR.csv")
    X, y, full = load(csv)
    pipe, cat, num = build_pipeline(X)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    # --- tune on ROC-AUC; accuracy is meaningless at a 16% base rate -------
    grid = {
        "rf__n_estimators": [300, 500, 800],
        "rf__max_depth": [None, 6, 10, 16],
        "rf__min_samples_leaf": [1, 2, 4, 8],
        "rf__min_samples_split": [2, 5, 10],
        "rf__max_features": ["sqrt", "log2", 0.3],
        "rf__class_weight": ["balanced", "balanced_subsample", None],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    search = RandomizedSearchCV(
        pipe, grid, n_iter=60, scoring="roc_auc", cv=cv,
        random_state=SEED, n_jobs=-1, refit=True)
    search.fit(X_tr, y_tr)
    best = search.best_estimator_

    # --- pick the decision threshold on the TRAIN folds, never on test ----
    oof = cross_val_predict(best, X_tr, y_tr, cv=cv,
                            method="predict_proba", n_jobs=-1)[:, 1]
    prec, rec, thr = precision_recall_curve(y_tr, oof)
    f1s = np.divide(2 * prec * rec, prec + rec,
                    out=np.zeros_like(prec), where=(prec + rec) > 0)
    best_thr = float(thr[int(np.argmax(f1s[:-1]))])

    # --- evaluate once, on the held-out set -------------------------------
    proba = best.predict_proba(X_te)[:, 1]
    pred_default = (proba >= 0.5).astype(int)
    pred_tuned = (proba >= best_thr).astype(int)

    metrics = {
        "n_rows": int(len(full)),
        "attrition_rate": float(y.mean()),
        "best_params": {k.replace("rf__", ""): v
                        for k, v in search.best_params_.items()},
        "cv_roc_auc_mean": float(search.best_score_),
        "threshold": best_thr,
        "test": {
            "roc_auc": float(roc_auc_score(y_te, proba)),
            "pr_auc": float(average_precision_score(y_te, proba)),
            "baseline_pr_auc": float(y_te.mean()),
            "f1_at_0.5": float(f1_score(y_te, pred_default)),
            "f1_at_threshold": float(f1_score(y_te, pred_tuned)),
            "accuracy_all_no": float(1 - y_te.mean()),
            "confusion_at_threshold": confusion_matrix(y_te, pred_tuned).tolist(),
            "report_at_threshold": classification_report(
                y_te, pred_tuned, target_names=["Stay", "Leave"],
                output_dict=True, zero_division=0),
        },
    }

    # --- permutation importance: impurity importance inflates high-card --
    perm = permutation_importance(best, X_te, y_te, n_repeats=20,
                                  random_state=SEED, scoring="roc_auc",
                                  n_jobs=-1)
    imp = (pd.DataFrame({"feature": X.columns,
                         "importance": perm.importances_mean,
                         "std": perm.importances_std})
           .sort_values("importance", ascending=False)
           .reset_index(drop=True))
    metrics["permutation_importance"] = imp.to_dict("records")

    # --- how the forest grows: score as trees are added, one by one ------
    # Averaging the first n trees' probabilities reproduces exactly what a
    # forest of n trees would have predicted, so this needs no refitting.
    pre_fitted = best.named_steps["pre"]
    rf_fitted = best.named_steps["rf"]
    Xt_te = pre_fitted.transform(X_te)
    per_tree = np.array([t.predict_proba(Xt_te)[:, 1]
                         for t in rf_fitted.estimators_])
    running = (np.cumsum(per_tree, axis=0)
               / np.arange(1, len(per_tree) + 1)[:, None])
    checkpoints = [n for n in [1, 2, 3, 5, 8, 12, 20, 30, 50, 75, 100, 150,
                               200, 300, 400, 500, 650, 800]
                   if n <= len(per_tree)]
    metrics["growth_curve"] = [
        {"trees": n, "roc_auc": float(roc_auc_score(y_te, running[n - 1]))}
        for n in checkpoints]
    metrics["n_trees"] = int(len(rf_fitted.estimators_))
    metrics["single_tree_roc_auc"] = float(roc_auc_score(y_te, per_tree[0]))
    metrics["single_tree_spread"] = [
        float(roc_auc_score(y_te, per_tree[i]))
        for i in range(min(25, len(per_tree)))]
    metrics["feature_names_out"] = pre_fitted.get_feature_names_out().tolist()

    fpr, tpr, _ = roc_curve(y_te, proba)
    metrics["roc_curve"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
    # prec/rec are one longer than thr; the app trims them to align.
    metrics["pr_curve"] = {"precision": prec.tolist(), "recall": rec.tolist(),
                           "threshold": thr.tolist()}

    # --- metadata so the app can build its form without the csv ----------
    meta = {
        "categorical": {c: sorted(X[c].dropna().unique().tolist()) for c in cat},
        "numeric": {c: {"min": float(X[c].min()), "max": float(X[c].max()),
                        "median": float(X[c].median())} for c in num},
        "column_order": X.columns.tolist(),
        "threshold": best_thr,
    }

    dump({"pipeline": best, "meta": meta, "metrics": metrics},
         HERE / "model.joblib")
    (HERE / "metrics.json").write_text(json.dumps(metrics, indent=2))

    t = metrics["test"]
    print(f"CV ROC-AUC      {metrics['cv_roc_auc_mean']:.3f}")
    print(f"Test ROC-AUC    {t['roc_auc']:.3f}")
    print(f"Test PR-AUC     {t['pr_auc']:.3f}  (baseline {t['baseline_pr_auc']:.3f})")
    print(f"Threshold       {best_thr:.3f}")
    print(f"F1 @0.5         {t['f1_at_0.5']:.3f}")
    print(f"F1 @threshold   {t['f1_at_threshold']:.3f}")
    print("\nconfusion @threshold  [[TN FP] [FN TP]]")
    print(np.array(t["confusion_at_threshold"]))
    print("\n" + classification_report(y_te, pred_tuned,
                                       target_names=["Stay", "Leave"],
                                       zero_division=0))
    print("top 12 features by permutation importance (ROC-AUC drop)")
    print(imp.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
