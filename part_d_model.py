"""Part D: Churn modeling, leakage detection, CV comparison, imbalance handling, threshold optimization, and OOF scoring."""
import json
import os

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

NUMERIC_CANDIDATES = [
    "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
    "tickets_90d", "avg_resolution_hours", "high_priority_tickets",
    "usage_change_pct", "usage_3m_avg_gb",
]
CANDIDATES = NUMERIC_CANDIDATES + ["line", "contract"]


def load_features(path="outputs/subscriber_features.csv"):
    df = pd.read_csv(path)
    df["tickets_90d"] = df["tickets_90d"].fillna(0.0)
    df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0.0)
    X = pd.get_dummies(df[CANDIDATES], columns=["line", "contract"], drop_first=True).astype(float)
    y = df["churned"].astype(int)
    return df, X, y


def run_leakage_checks(df, X_train, X_test, y_train, y_test, y_all):
    scan_rows = []
    scan_cols = list(NUMERIC_CANDIDATES) + ["retention_offer_declined", "cancellation_reason"]
    for col in scan_cols:
        if col == "cancellation_reason":
            vals = df[col].fillna("").astype(str).str.strip().ne("").astype(float)
        elif col == "avg_resolution_hours":
            vals = df[col].fillna(df[col].median()).astype(float)
        else:
            vals = df[col].astype(float)
        a = float(roc_auc_score(y_all, vals))
        auc = max(a, 1.0 - a)
        scan_rows.append({
            "feature": col,
            "single_feature_auc": round(auc, 4),
            "flagged": bool(auc >= 0.90),
        })
    scan_df = pd.DataFrame(scan_rows).sort_values("single_feature_auc", ascending=False).reset_index(drop=True)
    scan_df.to_csv("outputs/leakage_scan.csv", index=False)

    # Compare clean vs with_leaks LR on train/test split
    leak_df = pd.DataFrame({
        "retention_offer_declined": df["retention_offer_declined"].astype(float),
        "cancellation_reason_present": df["cancellation_reason"].fillna("").astype(str).str.strip().ne("").astype(float),
    }, index=df.index)
    X_with_leaks_train = pd.concat([X_train, leak_df.loc[X_train.index]], axis=1)
    X_with_leaks_test = pd.concat([X_test, leak_df.loc[X_test.index]], axis=1)

    comp_rows = []
    for variant, Xtr, Xte in [("clean", X_train, X_test), ("with_leaks", X_with_leaks_train, X_with_leaks_test)]:
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(max_iter=1000, random_state=42))
        pipe.fit(Xtr, y_train)
        probs = pipe.predict_proba(Xte)[:, 1]
        auc = float(roc_auc_score(y_test, probs))
        coefs = np.abs(pipe.named_steps["logisticregression"].coef_[0])
        max_idx = int(np.argmax(coefs))
        largest = float(coefs[max_idx])
        median_other = float(np.median(np.delete(coefs, max_idx)))
        comp_rows.append({
            "variant": variant,
            "test_auc": round(auc, 4),
            "largest_abs_coefficient": round(largest, 4),
            "median_abs_other_coefficients": round(median_other, 4),
        })
    pd.DataFrame(comp_rows).to_csv("outputs/leakage_model_comparison.csv", index=False)


def run_model_comparison(X_train, y_train, cv):
    models = [
        ("lr", LogisticRegression(max_iter=1000, random_state=42)),
        ("knn_k3", KNeighborsClassifier(n_neighbors=3)),
        ("knn_k5", KNeighborsClassifier(n_neighbors=5)),
        ("knn_k7", KNeighborsClassifier(n_neighbors=7)),
        ("knn_k9", KNeighborsClassifier(n_neighbors=9)),
        ("knn_k11", KNeighborsClassifier(n_neighbors=11)),
        ("knn_k7_manhattan", KNeighborsClassifier(n_neighbors=7, p=1)),
        ("dt_entropy", DecisionTreeClassifier(criterion="entropy", random_state=42)),
        ("dt_gini", DecisionTreeClassifier(criterion="gini", random_state=42)),
        ("dt_entropy_d4", DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=42)),
        ("rf_10", RandomForestClassifier(n_estimators=10, random_state=42)),
        ("rf_20", RandomForestClassifier(n_estimators=20, random_state=42)),
        ("rf_50", RandomForestClassifier(n_estimators=50, random_state=42)),
        ("rf_100", RandomForestClassifier(n_estimators=100, random_state=42)),
        ("gb_lr0.1", GradientBoostingClassifier(learning_rate=0.1, max_depth=3, n_estimators=100, random_state=42)),
        ("gb_lr0.5", GradientBoostingClassifier(learning_rate=0.5, max_depth=3, n_estimators=100, random_state=42)),
    ]

    rows = []
    for name, est in models:
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), est)
        res = cross_validate(
            pipe, X_train, y_train, cv=cv,
            scoring=["f1", "roc_auc", "accuracy"],
            return_train_score=True,
        )
        f1_m = float(np.mean(res["test_f1"]))
        f1_s = float(np.std(res["test_f1"], ddof=1))
        auc_m = float(np.mean(res["test_roc_auc"]))
        auc_s = float(np.std(res["test_roc_auc"], ddof=1))
        rows.append({
            "model": name,
            "cv_f1_mean": round(f1_m, 4),
            "cv_f1_std": round(f1_s, 4),
            "cv_auc_mean": round(auc_m, 4),
            "cv_auc_std": round(auc_s, 4),
            "cv_auc_low": round(auc_m - 2 * auc_s, 4),
            "cv_auc_high": round(auc_m + 2 * auc_s, 4),
            "cv_accuracy_mean": round(float(np.mean(res["test_accuracy"])), 4),
            "train_accuracy_mean": round(float(np.mean(res["train_accuracy"])), 4),
            "fit_seconds_mean": round(float(np.mean(res["fit_time"])), 6),
        })
    pd.DataFrame(rows).to_csv("outputs/model_comparison.csv", index=False)


def run_imbalance_comparison(X_train, X_test, y_train, y_test):
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(imputer.fit_transform(X_train))
    X_te = scaler.transform(imputer.transform(X_test))

    lr_none = LogisticRegression(max_iter=1000, random_state=42).fit(X_tr, y_train)
    lr_bal = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42).fit(X_tr, y_train)
    X_sm, y_sm = SMOTE(random_state=42).fit_resample(X_tr, y_train)
    lr_sm = LogisticRegression(max_iter=1000, random_state=42).fit(X_sm, y_sm)

    rows = []
    for strat, clf in [("none", lr_none), ("class_weight_balanced", lr_bal), ("smote", lr_sm)]:
        preds = clf.predict(X_te)
        probs = clf.predict_proba(X_te)[:, 1]
        rows.append({
            "strategy": strat,
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        })
    pd.DataFrame(rows).to_csv("outputs/imbalance_comparison.csv", index=False)

    return lr_none, X_te, len(y_sm), int(y_sm.sum())


def run_threshold_selection(lr_none, X_te, y_test):
    probs = lr_none.predict_proba(X_te)[:, 1]
    y_true = y_test.to_numpy(dtype=int)
    rows = []
    for i in range(13):
        t = round(0.10 + 0.05 * i, 2)
        preds = (probs >= t).astype(int)
        tp = int(((preds == 1) & (y_true == 1)).sum())
        fp = int(((preds == 1) & (y_true == 0)).sum())
        fn = int(((preds == 0) & (y_true == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        net_val = tp * 0.35 * 4800.0 - (tp + fp) * 500.0
        rows.append({
            "threshold": t,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "net_value_inr": round(net_val, 2),
        })
    t_df = pd.DataFrame(rows)
    t_df.to_csv("outputs/threshold_table.csv", index=False)

    best_nv_row = t_df.loc[t_df["net_value_inr"].idxmax()]
    # Tie-break F1 optimal by lower threshold (idxmax returns first occurrence, and table is ascending in threshold)
    best_f1_row = t_df.loc[t_df["f1"].idxmax()]

    chosen = {
        "threshold": float(best_nv_row["threshold"]),
        "net_value_inr": float(best_nv_row["net_value_inr"]),
        "f1_optimal_threshold": float(best_f1_row["threshold"]),
        "net_value_at_f1_optimal_inr": float(best_f1_row["net_value_inr"]),
    }
    with open("outputs/chosen_threshold.json", "w", encoding="utf-8") as f:
        json.dump(chosen, f, indent=2)
    return chosen["threshold"]


def run_coefficients_and_oof(df, X, y, lr_none, threshold, cv):
    coef_df = pd.DataFrame({
        "feature": list(X.columns),
        "coefficient": [round(float(c), 4) for c in lr_none.coef_[0]],
    })
    coef_df.to_csv("outputs/lr_coefficients.csv", index=False)

    pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=42),
    )
    oof_probs = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    oof_auc = float(roc_auc_score(y, oof_probs))
    rounded_probs = np.round(oof_probs, 4)

    def _band(p):
        if p >= threshold:
            return "High"
        if p >= threshold / 2.0:
            return "Medium"
        return "Low"

    bands = [_band(p) for p in rounded_probs]
    scores_df = pd.DataFrame({
        "subscriber_id": df["subscriber_id"],
        "churn_probability": rounded_probs,
        "risk_band": bands,
    })
    scores_df.to_csv("outputs/churn_scores.csv", index=False)

    tmp = scores_df.copy()
    tmp["churned"] = y.to_numpy()
    rows_per_band = {}
    churn_rate_per_band = {}
    for b in ["High", "Medium", "Low"]:
        sub = tmp[tmp["risk_band"] == b]
        rows_per_band[b] = int(len(sub))
        churn_rate_per_band[b] = round(float(sub["churned"].mean()), 4) if len(sub) > 0 else 0.0

    summary = {
        "oof_roc_auc": round(oof_auc, 4),
        "threshold": threshold,
        "rows_per_band": rows_per_band,
        "churn_rate_per_band": churn_rate_per_band,
    }
    with open("outputs/churn_scores_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def main():
    os.makedirs("outputs", exist_ok=True)
    df, X, y = load_features()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    cv = StratifiedKFold(5, shuffle=True, random_state=42)

    run_leakage_checks(df, X_train, X_test, y_train, y_test, y)
    run_model_comparison(X_train, y_train, cv)
    lr_none, X_te, smote_rows, smote_churners = run_imbalance_comparison(X_train, X_test, y_train, y_test)

    lazy_preds = np.zeros_like(y_test)
    split_baseline = {
        "train_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": round(float(accuracy_score(y_test, lazy_preds)), 4),
        "lazy_recall": int(recall_score(y_test, lazy_preds, zero_division=0)),
        "smote_train_rows": smote_rows,
        "smote_train_churners": smote_churners,
    }
    with open("outputs/split_and_baseline.json", "w", encoding="utf-8") as f:
        json.dump(split_baseline, f, indent=2)

    chosen_t = run_threshold_selection(lr_none, X_te, y_test)
    run_coefficients_and_oof(df, X, y, lr_none, chosen_t, cv)
    print("Part D complete. Chosen threshold:", chosen_t)


if __name__ == "__main__":
    main()
