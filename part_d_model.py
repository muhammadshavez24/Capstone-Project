"""Part D Churn Model: leakage check, 16-model CV comparison, imbalance handling, threshold tuning, OOF scoring."""
import json
import os

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

NUMERIC_CANDIDATES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
]
CANDIDATES = NUMERIC_CANDIDATES + ["line", "contract"]


def load_data():
    df = pd.read_csv("outputs/subscriber_features.csv")
    df["tickets_90d"] = df["tickets_90d"].fillna(0)
    df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)
    X = pd.get_dummies(df[CANDIDATES], columns=["line", "contract"], drop_first=True).astype(float)
    y = df["churned"].astype(int)
    return df, X, y


def run_leakage_check(df, X_train, X_test, y_train, y_test, y):
    scan_rows = []
    for col in NUMERIC_CANDIDATES:
        vals = df[col].copy()
        if col == "avg_resolution_hours":
            vals = vals.fillna(vals.median())
        a = float(roc_auc_score(y, vals))
        auc = max(a, 1.0 - a)
        scan_rows.append({"feature": col, "single_feature_auc": round(auc, 4), "flagged": bool(auc >= 0.90)})

    for col in ["retention_offer_declined", "cancellation_reason"]:
        if col == "cancellation_reason":
            vals = (df[col].fillna("").astype(str).str.strip() != "").astype(int)
        else:
            vals = df[col].astype(int)
        a = float(roc_auc_score(y, vals))
        auc = max(a, 1.0 - a)
        scan_rows.append({"feature": col, "single_feature_auc": round(auc, 4), "flagged": bool(auc >= 0.90)})

    pd.DataFrame(scan_rows).to_csv("outputs/leakage_scan.csv", index=False)

    X_leaks = X_train.index
    leak_cols = pd.DataFrame({
        "retention_offer_declined": df["retention_offer_declined"].astype(float),
        "cancellation_reason_present": (df["cancellation_reason"].fillna("").astype(str).str.strip() != "").astype(float),
    }, index=df.index)
    X_full = pd.concat([pd.concat([X_train, X_test]).sort_index(), leak_cols], axis=1)
    X_train_leaks = X_full.loc[X_train.index]
    X_test_leaks = X_full.loc[X_test.index]

    comp_rows = []
    for variant, Xtr, Xte in [("clean", X_train, X_test), ("with_leaks", X_train_leaks, X_test_leaks)]:
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
        pipe.fit(Xtr, y_train)
        probs = pipe.predict_proba(Xte)[:, 1]
        auc = float(roc_auc_score(y_test, probs))
        coefs = np.abs(pipe.named_steps["logisticregression"].coef_[0])
        max_idx = int(np.argmax(coefs))
        largest = float(coefs[max_idx])
        others = np.delete(coefs, max_idx)
        comp_rows.append({
            "variant": variant,
            "test_auc": round(auc, 4),
            "largest_abs_coefficient": round(largest, 4),
            "median_abs_other_coefficients": round(float(np.median(others)), 4),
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
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["f1", "roc_auc", "accuracy"],
            return_train_score=True,
        )
        auc_mean = float(np.mean(res["test_roc_auc"]))
        auc_std = float(np.std(res["test_roc_auc"], ddof=1))
        rows.append({
            "model": name,
            "cv_f1_mean": round(float(np.mean(res["test_f1"])), 4),
            "cv_f1_std": round(float(np.std(res["test_f1"], ddof=1)), 4),
            "cv_auc_mean": round(auc_mean, 4),
            "cv_auc_std": round(auc_std, 4),
            "cv_auc_low": round(auc_mean - 2.0 * auc_std, 4),
            "cv_auc_high": round(auc_mean + 2.0 * auc_std, 4),
            "cv_accuracy_mean": round(float(np.mean(res["test_accuracy"])), 4),
            "train_accuracy_mean": round(float(np.mean(res["train_accuracy"])), 4),
            "fit_seconds_mean": round(float(np.mean(res["fit_time"])), 4),
        })
    pd.DataFrame(rows).to_csv("outputs/model_comparison.csv", index=False)


def run_imbalance_and_thresholds(X_train, X_test, y_train, y_test, split_info):
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)
    X_train_sc = scaler.fit_transform(X_train_imp)
    X_test_sc = scaler.transform(X_test_imp)

    lr_none = LogisticRegression(max_iter=1000, random_state=42).fit(X_train_sc, y_train)
    lr_bal = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42).fit(X_train_sc, y_train)
    X_sm, y_sm = SMOTE(random_state=42).fit_resample(X_train_sc, y_train)
    lr_smote = LogisticRegression(max_iter=1000, random_state=42).fit(X_sm, y_sm)

    split_info["smote_train_rows"] = int(len(X_sm))
    split_info["smote_train_churners"] = int(np.sum(y_sm))
    with open("outputs/split_and_baseline.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2)

    imb_rows = []
    for name, clf in [("none", lr_none), ("class_weight_balanced", lr_bal), ("smote", lr_smote)]:
        preds = clf.predict(X_test_sc)
        probs = clf.predict_proba(X_test_sc)[:, 1]
        imb_rows.append({
            "strategy": name,
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds)), 4),
            "f1": round(float(f1_score(y_test, preds)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        })
    pd.DataFrame(imb_rows).to_csv("outputs/imbalance_comparison.csv", index=False)

    probs = lr_none.predict_proba(X_test_sc)[:, 1]
    thresh_rows = []
    for i in range(13):
        t = round(0.10 + 0.05 * i, 2)
        pred = (probs >= t).astype(int)
        tp = int(np.sum((pred == 1) & (y_test == 1)))
        fp = int(np.sum((pred == 1) & (y_test == 0)))
        fn = int(np.sum((pred == 0) & (y_test == 1)))
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        net_val = float(tp * 0.35 * 4800.0 - (tp + fp) * 500.0)
        thresh_rows.append({
            "threshold": t,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "net_value_inr": round(net_val, 2),
        })
    tdf = pd.DataFrame(thresh_rows)
    tdf.to_csv("outputs/threshold_table.csv", index=False)

    best_nv_row = tdf.loc[tdf["net_value_inr"].idxmax()]
    best_f1_row = tdf.loc[tdf["f1"].idxmax()]
    chosen_t = float(best_nv_row["threshold"])
    chosen = {
        "threshold": chosen_t,
        "net_value_inr": float(best_nv_row["net_value_inr"]),
        "f1_optimal_threshold": float(best_f1_row["threshold"]),
        "net_value_at_f1_optimal_inr": float(best_f1_row["net_value_inr"]),
    }
    with open("outputs/chosen_threshold.json", "w", encoding="utf-8") as f:
        json.dump(chosen, f, indent=2)

    coef_df = pd.DataFrame({
        "feature": list(X_train.columns),
        "coefficient": [round(float(c), 4) for c in lr_none.coef_[0]],
    })
    coef_df.to_csv("outputs/lr_coefficients.csv", index=False)
    return chosen_t


def run_oof_scoring(df, X, y, cv, threshold):
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
    oof_probs = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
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

    scores_with_y = scores_df.copy()
    scores_with_y["churned"] = y.to_numpy()
    rows_per_band = {b: int((scores_with_y["risk_band"] == b).sum()) for b in ["High", "Medium", "Low"]}
    churn_rate_per_band = {
        b: round(float(scores_with_y.loc[scores_with_y["risk_band"] == b, "churned"].mean()), 4)
        for b in ["High", "Medium", "Low"]
    }
    summary = {
        "oof_roc_auc": round(float(roc_auc_score(y, oof_probs)), 4),
        "threshold": threshold,
        "rows_per_band": rows_per_band,
        "churn_rate_per_band": churn_rate_per_band,
    }
    with open("outputs/churn_scores_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def main():
    os.makedirs("outputs", exist_ok=True)
    df, X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)

    split_info = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": round(float(1.0 - y_test.mean()), 4),
        "lazy_recall": 0,
    }

    run_leakage_check(df, X_train, X_test, y_train, y_test, y)
    run_model_comparison(X_train, y_train, cv)
    chosen_t = run_imbalance_and_thresholds(X_train, X_test, y_train, y_test, split_info)
    run_oof_scoring(df, X, y, cv, chosen_t)
    print("Part D modeling complete.")


if __name__ == "__main__":
    main()
