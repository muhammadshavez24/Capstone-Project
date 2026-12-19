"""Part A Tasks 3, 5, 6: Audit raw subscribers, clean all three sources deterministically, and run imputation experiment."""
import hashlib
import json
import os
import random
import re

import numpy as np
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import MISSING_TOKENS, run_validation_report, safe_float, safe_int

SUBSCRIBER_CLEAN_COLS = [
    "subscriber_id", "name", "phone", "city", "plan_id", "contract",
    "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
    "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
    "tenure_months_imputed", "monthly_charges_inr_imputed",
    "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid",
]


def _is_missing_str(val):
    return str(val).strip() in MISSING_TOKENS


def audit_subscribers(raw_path="data/raw_subscribers.csv", plans_path="data/plans.csv",
                      out_path="outputs/audit_report.csv"):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    raw = pd.read_csv(raw_path, dtype=str, keep_default_na=False)
    plans = pd.read_csv(plans_path, dtype=str, keep_default_na=False)
    valid_plans = set(plans["plan_id"].str.strip())

    after_exact = raw.drop_duplicates(keep="first")

    tenure_out_of_range = 0
    charges_not_positive = 0
    billing_total_mismatch = 0
    unknown_plan_id = 0

    for _, row in raw.iterrows():
        pid = row["plan_id"].strip()
        if pid not in MISSING_TOKENS and pid not in valid_plans:
            unknown_plan_id += 1

        t_str = row["tenure_months"].strip()
        c_str = row["monthly_charges_inr"].strip()
        b_str = row["total_billed_inr"].strip()

        t_val, t_ok = (None, False) if t_str in MISSING_TOKENS else safe_float(t_str)
        c_val, c_ok = (None, False) if c_str in MISSING_TOKENS else safe_float(c_str)

        t_in_range = False
        if t_ok:
            if t_val < 1 or t_val > 72:
                tenure_out_of_range += 1
            else:
                t_in_range = True

        c_positive = False
        if c_ok:
            if c_val <= 0:
                charges_not_positive += 1
            else:
                c_positive = True

        if t_in_range and c_positive:
            b_val, b_ok = safe_float(b_str)
            if not b_ok or abs(b_val - t_val * c_val) > 1e-6:
                billing_total_mismatch += 1

    unparseable_signup = int(pd.to_datetime(raw["signup_date"], errors="coerce").isna().sum())

    checks = [
        ("rows", len(raw)),
        ("exact_duplicate_rows", int(raw.duplicated(keep="first").sum())),
        ("key_duplicate_rows_after_exact", int(after_exact.duplicated(subset=["subscriber_id"], keep="first").sum())),
        ("missing_tenure_months", int(raw["tenure_months"].map(_is_missing_str).sum())),
        ("missing_monthly_charges_inr", int(raw["monthly_charges_inr"].map(_is_missing_str).sum())),
        ("missing_support_calls_30d", int(raw["support_calls_30d"].map(_is_missing_str).sum())),
        ("missing_plan_id", int(raw["plan_id"].map(_is_missing_str).sum())),
        ("contract_distinct_raw", int(raw["contract"].nunique())),
        ("city_distinct_raw", int(raw["city"].nunique())),
        ("tenure_out_of_range", tenure_out_of_range),
        ("monthly_charges_not_positive", charges_not_positive),
        ("billing_total_mismatch", billing_total_mismatch),
        ("unparseable_signup_date", unparseable_signup),
        ("unknown_plan_id", unknown_plan_id),
    ]
    pd.DataFrame(checks, columns=["check", "value"]).to_csv(out_path, index=False)
    return dict(checks)


def _norm_ws(val):
    return re.sub(r"\s+", " ", str(val).strip())


def clean_subscribers_df(raw_df, valid_plans):
    """Apply all cleaning steps in order on a copy of raw_df. Returns (clean_df, rejected_list, stats)."""
    df = raw_df.copy()

    # 1. Trim every column and collapse repeated inner spaces
    for col in df.columns:
        df[col] = df[col].map(_norm_ws)

    # 2. Turn "", NA, null, None into missing except cancellation_reason
    for col in df.columns:
        if col != "cancellation_reason":
            df[col] = df[col].replace(list(MISSING_TOKENS), np.nan)

    # 3. Standardise name, phone, contract, city
    df["name"] = df["name"].map(lambda x: x.title() if pd.notna(x) else x)
    df["phone"] = df["phone"].map(lambda x: re.sub(r"\D", "", x)[-10:] if pd.notna(x) else x)
    df["contract"] = df["contract"].map(
        lambda x: x.lower().replace(" ", "-").replace("mnth-to-month", "month-to-month") if pd.notna(x) else x
    )
    df["city"] = df["city"].map(lambda x: x.title() if pd.notna(x) else x)

    # 4. Drop exact duplicate rows (keep first), then stale key duplicates (keep latest last_updated, tie: later in file)
    n_before_exact = len(df)
    df = df.drop_duplicates(keep="first").copy()
    exact_duplicates_dropped = n_before_exact - len(df)

    n_before_stale = len(df)
    df["_row_order"] = np.arange(len(df))
    df = df.sort_values(by=["subscriber_id", "last_updated", "_row_order"], ascending=[True, True, True])
    df = df.drop_duplicates(subset=["subscriber_id"], keep="last").drop(columns=["_row_order"]).copy()
    stale_key_duplicates_dropped = n_before_stale - len(df)

    # 5. Reject missing or unknown plan_id
    rejected = []
    keep_mask = []
    for _, row in df.iterrows():
        pid = row["plan_id"]
        sid = row["subscriber_id"]
        if pd.isna(pid):
            rejected.append({"entity": "subscriber", "record_id": sid, "reason": "missing_plan_id"})
            keep_mask.append(False)
        elif pid not in valid_plans:
            rejected.append({"entity": "subscriber", "record_id": sid, "reason": "unknown_plan_id"})
            keep_mask.append(False)
        else:
            keep_mask.append(True)
    df = df[keep_mask].copy()
    rejected_subscribers = len(rejected)

    # 6. Convert numeric columns; out-of-range tenure and non-positive charges become missing
    for col in ["tenure_months", "monthly_charges_inr", "support_calls_30d", "total_billed_inr",
                "retention_offer_declined", "churned"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.loc[(df["tenure_months"] < 1) | (df["tenure_months"] > 72), "tenure_months"] = np.nan
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = np.nan

    # 7. Impute and add boolean *_imputed flags
    df["tenure_months_imputed"] = df["tenure_months"].isna()
    df["monthly_charges_inr_imputed"] = df["monthly_charges_inr"].isna()
    df["support_calls_30d_imputed"] = df["support_calls_30d"].isna()

    tenure_median = df["tenure_months"].median()
    calls_median = df["support_calls_30d"].median()
    df["tenure_months"] = df["tenure_months"].fillna(tenure_median)
    df["support_calls_30d"] = df["support_calls_30d"].fillna(calls_median)

    plan_medians = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_medians)

    # 8. signup_date
    parsed_dates = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed_dates.isna()
    df["signup_date"] = parsed_dates.dt.strftime("%Y-%m-%d").fillna("")

    # 9. billing_mismatch (only where neither tenure nor charges were imputed)
    expected_total = df["tenure_months"] * df["monthly_charges_inr"]
    not_imputed = (~df["tenure_months_imputed"]) & (~df["monthly_charges_inr_imputed"])
    df["billing_mismatch"] = not_imputed & (
        df["total_billed_inr"].isna() | ((df["total_billed_inr"] - expected_total).abs() > 1e-6)
    )

    # 10. Sort by subscriber_id, reset index, cast integer columns
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    for col in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[col] = df[col].astype(int)

    df = df[SUBSCRIBER_CLEAN_COLS]

    stats = {
        "exact_duplicates_dropped": int(exact_duplicates_dropped),
        "stale_key_duplicates_dropped": int(stale_key_duplicates_dropped),
        "rejected_subscribers": int(rejected_subscribers),
        "imputed_tenure_months": int(df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(df["signup_date_invalid"].sum()),
        "subscribers_out": int(len(df)),
    }
    return df, rejected, stats


def clean_tickets_and_usage(clean_subs_df):
    valid_sids = set(clean_subs_df["subscriber_id"])

    # Tickets via paginated mock API
    raw_tickets, _ = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    tickets_df = pd.DataFrame(raw_tickets)
    tickets_df["created_at"] = pd.to_datetime(tickets_df["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")

    orphan_tickets = tickets_df[~tickets_df["subscriber_id"].isin(valid_sids)]
    rejected_tickets = [
        {"entity": "ticket", "record_id": row["ticket_id"], "reason": "orphan_subscriber"}
        for _, row in orphan_tickets.iterrows()
    ]
    clean_tickets = tickets_df[tickets_df["subscriber_id"].isin(valid_sids)].sort_values("ticket_id").reset_index(drop=True)
    ticket_cols = ["ticket_id", "subscriber_id", "created_at", "category", "channel", "priority",
                   "city", "agent_id", "resolution_hours", "text"]
    clean_tickets = clean_tickets[ticket_cols]

    # Monthly usage
    usage_df = pd.read_csv("data/monthly_usage.csv", dtype={"subscriber_id": str, "month": str, "data_gb": float})
    orphan_usage = usage_df[~usage_df["subscriber_id"].isin(valid_sids)]
    rejected_usage = [
        {"entity": "monthly_usage", "record_id": f"{row['subscriber_id']}|{row['month']}", "reason": "orphan_subscriber"}
        for _, row in orphan_usage.iterrows()
    ]
    clean_usage = usage_df[usage_df["subscriber_id"].isin(valid_sids)].reset_index(drop=True)

    return clean_tickets, clean_usage, rejected_tickets, rejected_usage


def run_imputation_experiment(clean_subs_df, out_path="outputs/imputation_experiment.csv"):
    eligible = clean_subs_df[~clean_subs_df["monthly_charges_inr_imputed"]].sort_values("subscriber_id").reset_index(drop=True)
    rng = random.Random(7)
    masked_idx = set(rng.sample(range(len(eligible)), 200))

    train = eligible.drop(index=list(masked_idx))
    test = eligible.loc[sorted(masked_idx)]
    y_true = test["monthly_charges_inr"].to_numpy(dtype=float)

    g_mean = train["monthly_charges_inr"].mean()
    g_median = train["monthly_charges_inr"].median()
    p_medians = train.groupby("plan_id")["monthly_charges_inr"].median().to_dict()

    mae_global_mean = float(np.mean(np.abs(y_true - g_mean)))
    mae_global_median = float(np.mean(np.abs(y_true - g_median)))
    pred_plan = test["plan_id"].map(p_medians).to_numpy(dtype=float)
    mae_plan_median = float(np.mean(np.abs(y_true - pred_plan)))

    exp_df = pd.DataFrame([
        {"strategy": "global_mean", "mae_inr": round(mae_global_mean, 4)},
        {"strategy": "global_median", "mae_inr": round(mae_global_median, 4)},
        {"strategy": "plan_median", "mae_inr": round(mae_plan_median, 4)},
    ])
    exp_df.to_csv(out_path, index=False)
    return exp_df


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_full_clean():
    os.makedirs("data/clean", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    raw_df = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    plans_df = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
    valid_plans = set(plans_df["plan_id"].str.strip())

    clean_subs, rejected_subs, sub_stats = clean_subscribers_df(raw_df, valid_plans)
    clean_subs.to_csv("data/clean/subscribers.csv", index=False)

    clean_tickets, clean_usage, rejected_tickets, rejected_usage = clean_tickets_and_usage(clean_subs)
    clean_tickets.to_csv("data/clean/tickets.csv", index=False)
    clean_usage.to_csv("data/clean/monthly_usage.csv", index=False)

    all_rejected = rejected_subs + rejected_tickets + rejected_usage
    pd.DataFrame(all_rejected, columns=["entity", "record_id", "reason"]).to_csv(
        "outputs/rejected_rows.csv", index=False
    )

    log = dict(sub_stats)
    log["tickets_out"] = int(len(clean_tickets))
    log["usage_rows_out"] = int(len(clean_usage))
    log["rejected_tickets"] = int(len(rejected_tickets))
    log["rejected_usage_rows"] = int(len(rejected_usage))
    return clean_subs, log


def main():
    audit_subscribers()
    clean_subs, log = run_full_clean()
    sha1 = _sha256_file("data/clean/subscribers.csv")

    # Second full run in the same script to prove repeatability
    clean_subs_2, _ = run_full_clean()
    sha2 = _sha256_file("data/clean/subscribers.csv")

    log["sha256_run1"] = sha1
    log["sha256_run2"] = sha2
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)

    run_validation_report()
    run_imputation_experiment(clean_subs_2)
    print("Clean log:", log)


if __name__ == "__main__":
    main()
