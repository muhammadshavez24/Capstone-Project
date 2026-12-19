# Note on rounding: SQLite rounds a half away from zero while pandas rounds it to the even digit,
# so the two engines can differ by 0.01 on an exact half (e.g. q08 S1861: -15.63 vs -15.62).
# Comparisons therefore use abs(a - b) <= 0.01 + 1e-9.
"""Part B Cross-Engine Reconciliation: SQLite vs pandas vs DuckDB."""
import re
import shutil
import time

import duckdb
import numpy as np
import pandas as pd

from build_db import get_connection


def _load_named_queries(path="queries.sql"):
    text = open(path, encoding="utf-8").read()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {name: sql.strip().rstrip(";") for name, sql in zip(parts[1::2], parts[2::2])}


def _frames_match(df_sql, df_other):
    if len(df_sql) != len(df_other) or list(df_sql.columns) != list(df_other.columns):
        return False
    for col in df_sql.columns:
        if pd.api.types.is_numeric_dtype(df_sql[col]) or pd.api.types.is_numeric_dtype(df_other[col]):
            a = pd.to_numeric(df_sql[col]).to_numpy(dtype=float)
            b = pd.to_numeric(df_other[col]).to_numpy(dtype=float)
            if not np.all(np.abs(a - b) <= 0.01 + 1e-9):
                return False
        else:
            if not (df_sql[col].astype(str).reset_index(drop=True) == df_other[col].astype(str).reset_index(drop=True)).all():
                return False
    return True


def pandas_q02(plans, subs):
    merged = plans.merge(subs, on="plan_id", how="inner")
    out = (
        merged.groupby("plan_id", as_index=False)
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churn_rate_pct=("churned", lambda s: 100.0 * s.sum() / len(s)),
        )
        .sort_values("plan_id")
        .reset_index(drop=True)
    )
    out["avg_charges_inr"] = out["avg_charges_inr"].round(2)
    out["churn_rate_pct"] = out["churn_rate_pct"].round(2)
    return out


def pandas_q03(plans, subs):
    counts = subs.groupby("plan_id", as_index=False)["subscriber_id"].count().rename(columns={"subscriber_id": "subscribers"})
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
    return df[df["row_num"] <= 3].sort_values(["city", "row_num"]).reset_index(drop=True)


def pandas_q08(usage):
    df = usage.sort_values(["subscriber_id", "month"]).reset_index(drop=True)
    df["usage_sep_gb"] = df.groupby("subscriber_id")["data_gb"].shift(1)
    df["usage_3m_avg_gb"] = (
        df.groupby("subscriber_id")["data_gb"]
        .rolling(3, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
        .round(2)
    )
    df = df[df["month"] == "2026-10"].copy()
    df["usage_oct_gb"] = df["data_gb"]
    df["usage_change_pct"] = (100.0 * (df["usage_oct_gb"] - df["usage_sep_gb"]) / df["usage_sep_gb"]).round(2)
    return df[["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]].sort_values("subscriber_id").reset_index(drop=True)


def duckdb_q07(subs):
    sql = """
    WITH ranked AS (
        SELECT
            city,
            subscriber_id,
            monthly_charges_inr,
            ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id ASC) AS row_num,
            RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
            DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
            ROUND(AVG(monthly_charges_inr) OVER (PARTITION BY city), 2) AS city_avg_charges_inr
        FROM subs
    )
    SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk, city_avg_charges_inr
    FROM ranked
    WHERE row_num <= 3
    ORDER BY city ASC, row_num ASC
    """
    return duckdb.sql(sql).df()


def duckdb_q08(usage):
    sql = """
    WITH win AS (
        SELECT
            subscriber_id,
            month,
            data_gb AS usage_oct_gb,
            LAG(data_gb, 1) OVER (PARTITION BY subscriber_id ORDER BY month) AS usage_sep_gb,
            AVG(data_gb) OVER (
                PARTITION BY subscriber_id
                ORDER BY month
                ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
            ) AS raw_3m_avg
        FROM usage
    )
    SELECT
        subscriber_id,
        usage_oct_gb,
        usage_sep_gb,
        ROUND(100.0 * (usage_oct_gb - usage_sep_gb) / usage_sep_gb, 2) AS usage_change_pct,
        ROUND(raw_3m_avg, 2) AS usage_3m_avg_gb
    FROM win
    WHERE month = '2026-10'
    ORDER BY subscriber_id ASC
    """
    return duckdb.sql(sql).df()


def main():
    shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")

    con = get_connection("data/care.db")
    try:
        plans = pd.read_sql_query("SELECT * FROM plans", con)
        subs = pd.read_sql_query("SELECT * FROM subscribers", con)
        tickets = pd.read_sql_query("SELECT * FROM tickets", con)
        usage = pd.read_sql_query("SELECT * FROM monthly_usage", con)

        unpaged_count = con.execute(
            """SELECT COUNT(*) FROM subscribers
               WHERE city IN ('Delhi', 'Pune')
                 AND monthly_charges_inr BETWEEN 600 AND 900
                 AND name LIKE 'A%'"""
        ).fetchone()[0]
        with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
            f.write(f"{unpaged_count}\n")

        queries = _load_named_queries()
        timings = []

        t0 = time.perf_counter()
        pd.read_sql_query(queries["q07_top_per_city"], con)
        timings.append(("sqlite", "q07", round(time.perf_counter() - t0, 6)))

        t0 = time.perf_counter()
        pd.read_sql_query(queries["q08_usage_trend"], con)
        timings.append(("sqlite", "q08", round(time.perf_counter() - t0, 6)))
    finally:
        con.close()

    t0 = time.perf_counter()
    pd_q07 = pandas_q07(subs)
    timings.append(("pandas", "q07", round(time.perf_counter() - t0, 6)))

    t0 = time.perf_counter()
    pd_q08 = pandas_q08(usage)
    timings.append(("pandas", "q08", round(time.perf_counter() - t0, 6)))

    t0 = time.perf_counter()
    dk_q07 = duckdb_q07(subs)
    timings.append(("duckdb", "q07", round(time.perf_counter() - t0, 6)))

    t0 = time.perf_counter()
    duckdb_q08(usage)
    timings.append(("duckdb", "q08", round(time.perf_counter() - t0, 6)))

    pd.DataFrame(timings, columns=["engine", "query", "seconds"]).to_csv("outputs/engine_comparison.csv", index=False)

    checks = [
        ("q02_plan_summary", "pandas", pd.read_csv("outputs/sql_q02_plan_summary.csv"), pandas_q02(plans, subs)),
        ("q03_plan_leftjoin", "pandas", pd.read_csv("outputs/sql_q03_plan_leftjoin.csv"), pandas_q03(plans, subs)),
        ("q05_set_operations", "pandas", pd.read_csv("outputs/sql_q05_set_operations.csv"), pandas_q05(tickets)),
        ("q07_top_per_city", "pandas", pd.read_csv("outputs/sql_q07_top_per_city.csv"), pd_q07),
        ("q08_usage_trend", "pandas", pd.read_csv("outputs/sql_q08_usage_trend.csv"), pd_q08),
        ("q07_top_per_city", "duckdb", pd.read_csv("outputs/sql_q07_top_per_city.csv"), dk_q07),
    ]

    rec_rows = []
    for qname, engine, df_sql, df_other in checks:
        rec_rows.append({
            "query": qname,
            "engine": engine,
            "rows_sql": len(df_sql),
            "rows_other": len(df_other),
            "match": bool(_frames_match(df_sql, df_other)),
        })

    rec_df = pd.DataFrame(rec_rows)
    rec_df.to_csv("outputs/sql_pandas_reconciliation.csv", index=False)
    print("q01_unpaged_rows.txt:", unpaged_count)
    print(rec_df.to_string(index=False))
    print(pd.DataFrame(timings, columns=["engine", "query", "seconds"]).to_string(index=False))


if __name__ == "__main__":
    main()
