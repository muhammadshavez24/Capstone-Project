"""Part A Audit, Clean, Repeatability Check, and Imputation Experiment."""
import csv
import hashlib
import json
import os
import random
import re

import numpy as np
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import MISSING_TOKENS, is_missing, safe_float, safe_int, write_validation_report

CLEAN_SUBSCRIBER_COLS = [
    "subscriber_id",
    "name",
    "phone",
    "city",
    "plan_id",
    "contract",
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "signup_date",
    "cancellation_reason",
    "retention_offer_declined",
    "churned",
    "tenure_months_imputed",
    "monthly_charges_inr_imputed",
    "support_calls_30d_imputed",
    "billing_mismatch",
    "signup_date_invalid",
]

TICKET_COLS = [
    "ticket_id",
    "subscriber_id",
    "created_at",
    "category",
    "channel",
    "priority",
    "city",
    "agent_id",
    "resolution_hours",
    "text",
]


def _collapse_spaces(val):
    return re.sub(r"\s+", " ", str(val).strip())


def audit_subscribers(raw_path="data/raw_subscribers.csv", plans_path="data/plans.csv"):
    """Audit raw_subscribers.csv and write outputs/audit_report.csv with exact 14 checks."""
    df = pd.read_csv(raw_path, dtype=str, keep_default_na=False)
    valid_plans = set(pd.read_csv(plans_path, dtype=str, keep_default_na=False)["plan_id"].str.strip())

    exact_dups = df.duplicated(keep="first")
    df_no_exact = df[~exact_dups]
    key_dups_after_exact = df_no_exact.duplicated(subset=["subscriber_id"], keep="first")

    tenure_out_of_range = 0
    charges_not_positive = 0
    billing_total_mismatch = 0
    unknown_plan_id = 0

    for _, row in df.iterrows():
        ok_t, t_val = safe_int(row["tenure_months"])
        ok_c, c_val = safe_float(row["monthly_charges_inr"])
        ok_b, b_val = safe_float(row["total_billed_inr"])

        if not is_missing(row["tenure_months"]) and ok_t and not (1 <= t_val <= 72):
            tenure_out_of_range += 1
        if not is_missing(row["monthly_charges_inr"]) and ok_c and c_val <= 0:
            charges_not_positive += 1
        if ok_t and (1 <= t_val <= 72) and ok_c and c_val > 0 and ok_b:
            if abs(b_val - (t_val * c_val)) > 1e-6:
                billing_total_mismatch += 1

        pid = row["plan_id"].strip()
        if not is_missing(pid) and pid not in valid_plans:
            unknown_plan_id += 1

    unparseable_signup = int(pd.to_datetime(df["signup_date"], errors="coerce").isna().sum())

    checks = [
        ("rows", len(df)),
        ("exact_duplicate_rows", int(exact_dups.sum())),
        ("key_duplicate_rows_after_exact", int(key_dups_after_exact.sum())),
        ("missing_tenure_months", int(df["tenure_months"].map(is_missing).sum())),
        ("missing_monthly_charges_inr", int(df["monthly_charges_inr"].map(is_missing).sum())),
        ("missing_support_calls_30d", int(df["support_calls_30d"].map(is_missing).sum())),
        ("missing_plan_id", int(df["plan_id"].map(is_missing).sum())),
        ("contract_distinct_raw", int(df["contract"].nunique())),
        ("city_distinct_raw", int(df["city"].nunique())),
        ("tenure_out_of_range", tenure_out_of_range),
        ("monthly_charges_not_positive", charges_not_positive),
        ("billing_total_mismatch", billing_total_mismatch),
        ("unparseable_signup_date", unparseable_signup),
        ("unknown_plan_id", unknown_plan_id),
    ]

    os.makedirs("outputs", exist_ok=True)
    pd.DataFrame(checks, columns=["check", "value"]).to_csv("outputs/audit_report.csv", index=False)
    return checks


def clean_subscribers(raw_df, valid_plans):
    """Apply the 10-step subscriber cleaning pipeline on a copy of raw_df."""
    df = raw_df.copy()
    rejected = []

    # 1. Trim every column and collapse repeated inner spaces
    for col in df.columns:
        df[col] = df[col].map(_collapse_spaces)

    # 2. Turn "", NA, null, None into missing in every column except cancellation_reason
    for col in df.columns:
        if col != "cancellation_reason":
            df[col] = df[col].where(~df[col].isin(MISSING_TOKENS), np.nan)

    # 3. Normalise string columns
    df["name"] = df["name"].map(lambda x: x.title() if pd.notna(x) else x)
    df["phone"] = df["phone"].map(lambda x: re.sub(r"\D", "", x)[-10:] if pd.notna(x) else x)
    df["contract"] = df["contract"].map(
        lambda x: x.lower().replace(" ", "-").replace("mnth-to-month", "month-to-month") if pd.notna(x) else x
    )
    df["city"] = df["city"].map(lambda x: x.title() if pd.notna(x) else x)

    # 4. Drop exact duplicates (keep first), then stale key duplicates (keep latest last_updated, tie -> later in file)
    before_exact = len(df)
    df = df.drop_duplicates(keep="first").copy()
    exact_duplicates_dropped = before_exact - len(df)

    before_stale = len(df)
    df["_row_order"] = np.arange(len(df))
    df = df.sort_values(by=["last_updated", "_row_order"], ascending=[True, True], kind="mergesort")
    df = df.drop_duplicates(subset=["subscriber_id"], keep="last").copy()
    df = df.drop(columns=["_row_order"])
    stale_key_duplicates_dropped = before_stale - len(df)

    # 5. Reject rows whose plan_id is missing or not in plans.csv
    keep_mask = []
    for _, row in df.iterrows():
        pid = row["plan_id"]
        if pd.isna(pid):
            rejected.append(("subscriber", row["subscriber_id"], "missing_plan_id"))
            keep_mask.append(False)
        elif pid not in valid_plans:
            rejected.append(("subscriber", row["subscriber_id"], "unknown_plan_id"))
            keep_mask.append(False)
        else:
            keep_mask.append(True)
    df = df[keep_mask].copy()
    rejected_subscribers = len(rejected)

    # 6. Convert numeric columns and invalidate out-of-range tenure / non-positive charges
    for col in ["tenure_months", "monthly_charges_inr", "support_calls_30d", "total_billed_inr", "retention_offer_declined", "churned"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.loc[(df["tenure_months"] < 1) | (df["tenure_months"] > 72), "tenure_months"] = np.nan
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = np.nan

    # 7. Impute with median (global for tenure/calls, per-plan_id for charges) and flag *_imputed
    df["tenure_months_imputed"] = df["tenure_months"].isna()
    df["monthly_charges_inr_imputed"] = df["monthly_charges_inr"].isna()
    df["support_calls_30d_imputed"] = df["support_calls_30d"].isna()

    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median())
    plan_medians = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_medians)

    # 8. Parse signup_date
    parsed_dates = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed_dates.isna()
    df["signup_date"] = parsed_dates.dt.strftime("%Y-%m-%d").fillna("")

    # 9. Flag billing_mismatch only where neither tenure nor charges were imputed
    eval_mask = (~df["tenure_months_imputed"]) & (~df["monthly_charges_inr_imputed"])
    expected_total = df["tenure_months"] * df["monthly_charges_inr"]
    df["billing_mismatch"] = eval_mask & (df["total_billed_inr"].sub(expected_total).abs() > 1e-6)

    # 10. Sort by subscriber_id, reset index, cast integer columns, select exact 19 columns
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    for int_col in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[int_col] = df[int_col].astype(int)

    df = df[CLEAN_SUBSCRIBER_COLS].copy()

    stats = {
        "exact_duplicates_dropped": exact_duplicates_dropped,
        "stale_key_duplicates_dropped": stale_key_duplicates_dropped,
        "rejected_subscribers": rejected_subscribers,
        "imputed_tenure_months": int(df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(df["signup_date_invalid"].sum()),
        "subscribers_out": len(df),
    }
    return df, rejected, stats


def clean_tickets_and_usage(clean_subs):
    """Fetch tickets via MockTicketAPI, clean tickets and monthly_usage against clean_subs."""
    valid_subs = set(clean_subs["subscriber_id"])
    rejected = []

    raw_tickets, _ = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    clean_ticket_rows = []
    for t in raw_tickets:
        if t["subscriber_id"] not in valid_subs:
            rejected.append(("ticket", t["ticket_id"], "orphan_subscriber"))
            continue
        t_copy = dict(t)
        t_copy["created_at"] = pd.to_datetime(t_copy["created_at"]).strftime("%Y-%m-%dT%H:%M:%S")
        clean_ticket_rows.append(t_copy)

    tickets_df = pd.DataFrame(clean_ticket_rows, columns=TICKET_COLS)
    tickets_df = tickets_df.sort_values("ticket_id").reset_index(drop=True)

    usage_raw = pd.read_csv("data/monthly_usage.csv", dtype={"subscriber_id": str, "month": str, "data_gb": float})
    keep_usage = []
    for _, row in usage_raw.iterrows():
        if row["subscriber_id"] not in valid_subs:
            rejected.append(("monthly_usage", f"{row['subscriber_id']}|{row['month']}", "orphan_subscriber"))
            keep_usage.append(False)
        else:
            keep_usage.append(True)
    usage_df = usage_raw[keep_usage].reset_index(drop=True)

    return tickets_df, usage_df, rejected


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_once():
    """Execute one full cleaning pass and write clean CSVs + rejected_rows.csv."""
    os.makedirs("data/clean", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    raw_df = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    valid_plans = set(pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)["plan_id"].str.strip())

    clean_subs, sub_rejected, sub_stats = clean_subscribers(raw_df, valid_plans)
    tickets_df, usage_df, other_rejected = clean_tickets_and_usage(clean_subs)

    clean_subs.to_csv("data/clean/subscribers.csv", index=False)
    tickets_df.to_csv("data/clean/tickets.csv", index=False)
    usage_df.to_csv("data/clean/monthly_usage.csv", index=False)

    all_rejected = sub_rejected + other_rejected
    pd.DataFrame(all_rejected, columns=["entity", "record_id", "reason"]).to_csv("outputs/rejected_rows.csv", index=False)

    sub_hash = _sha256_file("data/clean/subscribers.csv")
    log = dict(sub_stats)
    log["tickets_out"] = len(tickets_df)
    log["usage_rows_out"] = len(usage_df)
    log["rejected_tickets"] = sum(1 for e, _, _ in other_rejected if e == "ticket")
    log["rejected_usage_rows"] = sum(1 for e, _, _ in other_rejected if e == "monthly_usage")
    return log, sub_hash


def run_imputation_experiment(clean_subs):
    """Evaluate global_mean, global_median, and plan_median on 200 masked valid charges."""
    valid = clean_subs[~clean_subs["monthly_charges_inr_imputed"]].sort_values("subscriber_id").reset_index(drop=True)
    rng = random.Random(7)
    masked_idx = set(rng.sample(range(len(valid)), 200))

    train = valid.loc[~valid.index.isin(masked_idx)]
    test = valid.loc[valid.index.isin(masked_idx)]

    g_mean = train["monthly_charges_inr"].mean()
    g_median = train["monthly_charges_inr"].median()
    p_medians = train.groupby("plan_id")["monthly_charges_inr"].median().to_dict()

    actual = test["monthly_charges_inr"].to_numpy()
    mae_mean = float(np.mean(np.abs(actual - g_mean)))
    mae_median = float(np.mean(np.abs(actual - g_median)))
    mae_plan = float(np.mean(np.abs(actual - test["plan_id"].map(p_medians).to_numpy())))

    rows = [
        ("global_mean", round(mae_mean, 4)),
        ("global_median", round(mae_median, 4)),
        ("plan_median", round(mae_plan, 4)),
    ]
    pd.DataFrame(rows, columns=["strategy", "mae_inr"]).to_csv("outputs/imputation_experiment.csv", index=False)
    return rows


def main():
    audit_subscribers()

    log1, sha1 = run_once()
    log2, sha2 = run_once()
    assert sha1 == sha2, f"Non-repeatable cleaning output: {sha1} != {sha2}"

    clean_log = dict(log2)
    clean_log["sha256_run1"] = sha1
    clean_log["sha256_run2"] = sha2
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(clean_log, f, indent=2)

    with open("data/raw_subscribers.csv", newline="", encoding="utf-8") as f:
        raw_records = list(csv.DictReader(f))
    with open("data/clean/subscribers.csv", newline="", encoding="utf-8") as f:
        clean_records = list(csv.DictReader(f))
    write_validation_report(raw_records, clean_records, "outputs/validation_report.csv")

    clean_subs = pd.read_csv("data/clean/subscribers.csv")
    imp_rows = run_imputation_experiment(clean_subs)

    print("clean_log.json:", clean_log)
    print("imputation_experiment.csv:", imp_rows)


if __name__ == "__main__":
    main()
