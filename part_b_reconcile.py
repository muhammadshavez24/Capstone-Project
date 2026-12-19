"""Part B Task 4: Reconcile SQLite queries against pandas and DuckDB, benchmark timings, and copy subscriber_features.csv.

Note on rounding: SQL rounds a half away from zero while pandas rounds it to the even digit
(banker's rounding), so the two engines can differ by 0.01 on an exact half (e.g. S1861 in q08).
"""
import re
import shutil
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd


def _frames_match(df_sql, df_other, tol=0.01 + 1e-9):
    if list(df_sql.columns) != list(df_other.columns):
        return False
    if len(df_sql) != len(df_other):
        return False
    for col in df_sql.columns:
        s1 = df_sql[col]
        s2 = df_other[col]
        if pd.api.types.is_numeric_dtype(s1) or pd.api.types.is_numeric_dtype(s2):
            v1 = pd.to_numeric(s1, errors="coerce").to_numpy(dtype=float)
            v2 = pd.to_numeric(s2, errors="coerce").to_numpy(dtype=float)
            if not np.all(np.isclose(v1, v2, atol=tol, rtol=0, equal_nan=True)):
                return False
        else:
            if not (s1.fillna("").astype(str).tolist() == s2.fillna("").astype(str).tolist()):
                return False
    return True


def _load_named_queries():
    text = open("queries.sql", encoding="utf-8").read()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {name: sql.strip().rstrip(";") for name, sql in zip(parts[1::2], parts[2::2])}


def pandas_q02(plans, subs):
    m = plans.merge(subs, on="plan_id", how="inner")
    g = m.groupby("plan_id", as_index=False).agg(
        subscribers=("subscriber_id", "count"),
        avg_charges_inr=("monthly_charges_inr", "mean"),
        churn_sum=("churned", "sum"),
    )
    g["avg_charges_inr"] = g["avg_charges_inr"].round(2)
    g["churn_rate_pct"] = (100.0 * g["churn_sum"] / g["subscribers"]).round(2)
    return g[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]].sort_values("plan_id").reset_index(drop=True)


def pandas_q03(plans, subs):
    counts = subs.groupby("plan_id", as_index=False).agg(subscribers=("subscriber_id", "count"))
    out = plans[["plan_id", "plan_name"]].merge(counts, on="plan_id", how="left")
    out["subscribers"] = out["subscribers"].fillna(0).astype(int)
    return out.sort_values("plan_id").reset_index(drop=True)


def pandas_q05(tickets):
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"].unique())
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"].unique())
    return pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router),
    }])


def pandas_q07(subs):
    df = subs[["city", "subscriber_id", "monthly_charges_inr"]].copy()
    df = df.sort_values(["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True]).reset_index(drop=True)
    df["row_num"] = df.groupby("city").cumcount() + 1
    df["rnk"] = df.groupby("city")["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    df["dense_rnk"] = df.groupby("city")["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
    df["city_avg_charges_inr"] = df.groupby("city")["monthly_charges_inr"].transform("mean").round(2)
    out = df[df["row_num"] <= 3].sort_values(["city", "row_num"]).reset_index(drop=True)
    return out[["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"]]


def pandas_q08(usage):
    df = usage.sort_values(["subscriber_id", "month"]).copy()
    df["usage_oct_gb"] = df["data_gb"]
    df["usage_sep_gb"] = df.groupby("subscriber_id")["data_gb"].shift(1)
    df["usage_3m_avg_gb"] = (
        df.groupby("subscriber_id")["data_gb"]
        .rolling(3, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
        .round(2)
    )
    df["usage_change_pct"] = (100.0 * (df["usage_oct_gb"] - df["usage_sep_gb"]) / df["usage_sep_gb"]).round(2)
    oct_df = df[df["month"] == "2026-10"].sort_values("subscriber_id").reset_index(drop=True)
    return oct_df[["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]]


def duckdb_q07(subscribers, queries):
    return duckdb.sql(queries["q07_top_per_city"]).df()


def duckdb_q08(monthly_usage, queries):
    return duckdb.sql(queries["q08_usage_trend"]).df()


def main():
    # Copy q09 output to outputs/subscriber_features.csv
    shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")

    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")

    # q01 unpaged count
    unpaged_cnt = con.execute(
        """SELECT COUNT(*) FROM subscribers
           WHERE city IN ('Delhi', 'Pune')
             AND monthly_charges_inr BETWEEN 600 AND 900
             AND name LIKE 'A%'"""
    ).fetchone()[0]
    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
        f.write(f"{unpaged_cnt}\n")

    queries = _load_named_queries()

    plans = pd.read_csv("data/plans.csv")
    subs = pd.read_csv("data/clean/subscribers.csv")
    subs["autopay"] = (subs["autopay"] == "Yes").astype(int)
    tickets = pd.read_csv("data/clean/tickets.csv")
    usage = pd.read_csv("data/clean/monthly_usage.csv")

    sql_q02 = pd.read_csv("outputs/sql_q02_plan_summary.csv")
    sql_q03 = pd.read_csv("outputs/sql_q03_plan_leftjoin.csv")
    sql_q05 = pd.read_csv("outputs/sql_q05_set_operations.csv")
    sql_q07 = pd.read_csv("outputs/sql_q07_top_per_city.csv")
    sql_q08 = pd.read_csv("outputs/sql_q08_usage_trend.csv")

    pd_q02 = pandas_q02(plans, subs)
    pd_q03 = pandas_q03(plans, subs)
    pd_q05 = pandas_q05(tickets)

    t0 = time.perf_counter()
    pd_q07 = pandas_q07(subs)
    t_pd_q07 = time.perf_counter() - t0

    t0 = time.perf_counter()
    pd_q08 = pandas_q08(usage)
    t_pd_q08 = time.perf_counter() - t0

    subscribers = subs  # local variable name for duckdb.sql
    monthly_usage = usage
    t0 = time.perf_counter()
    ddb_q07 = duckdb_q07(subscribers, queries)
    t_ddb_q07 = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = duckdb_q08(monthly_usage, queries)
    t_ddb_q08 = time.perf_counter() - t0

    t0 = time.perf_counter()
    pd.read_sql_query(queries["q07_top_per_city"], con)
    t_sql_q07 = time.perf_counter() - t0

    t0 = time.perf_counter()
    pd.read_sql_query(queries["q08_usage_trend"], con)
    t_sql_q08 = time.perf_counter() - t0

    con.close()

    recon_rows = [
        {"query": "q02_plan_summary", "engine": "pandas", "rows_sql": len(sql_q02), "rows_other": len(pd_q02), "match": _frames_match(sql_q02, pd_q02)},
        {"query": "q03_plan_leftjoin", "engine": "pandas", "rows_sql": len(sql_q03), "rows_other": len(pd_q03), "match": _frames_match(sql_q03, pd_q03)},
        {"query": "q05_set_operations", "engine": "pandas", "rows_sql": len(sql_q05), "rows_other": len(pd_q05), "match": _frames_match(sql_q05, pd_q05)},
        {"query": "q07_top_per_city", "engine": "pandas", "rows_sql": len(sql_q07), "rows_other": len(pd_q07), "match": _frames_match(sql_q07, pd_q07)},
        {"query": "q08_usage_trend", "engine": "pandas", "rows_sql": len(sql_q08), "rows_other": len(pd_q08), "match": _frames_match(sql_q08, pd_q08)},
        {"query": "q07_top_per_city", "engine": "duckdb", "rows_sql": len(sql_q07), "rows_other": len(ddb_q07), "match": _frames_match(sql_q07, ddb_q07)},
    ]
    pd.DataFrame(recon_rows).to_csv("outputs/sql_pandas_reconciliation.csv", index=False)

    bench_rows = [
        {"engine": "sqlite", "query": "q07_top_per_city", "seconds": round(t_sql_q07, 6)},
        {"engine": "sqlite", "query": "q08_usage_trend", "seconds": round(t_sql_q08, 6)},
        {"engine": "pandas", "query": "q07_top_per_city", "seconds": round(t_pd_q07, 6)},
        {"engine": "pandas", "query": "q08_usage_trend", "seconds": round(t_pd_q08, 6)},
        {"engine": "duckdb", "query": "q07_top_per_city", "seconds": round(t_ddb_q07, 6)},
        {"engine": "duckdb", "query": "q08_usage_trend", "seconds": round(t_ddb_q08, 6)},
    ]
    pd.DataFrame(bench_rows).to_csv("outputs/engine_comparison.csv", index=False)

    print("Reconciliation:\n", pd.DataFrame(recon_rows))
    print("Engine comparison:\n", pd.DataFrame(bench_rows))


if __name__ == "__main__":
    main()
