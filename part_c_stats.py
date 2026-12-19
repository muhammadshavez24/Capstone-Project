"""Part C Tasks 1-4: Descriptives, outliers, sampling, CLT, hypothesis tests, CIs, and error rates."""
import json
import math
import os

import numpy as np
import pandas as pd
from scipy import stats

METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def load_closed_tickets(path="data/clean/tickets.csv"):
    df = pd.read_csv(path)
    closed = df[df["resolution_hours"].notna()].copy()
    closed["resolution_hours"] = closed["resolution_hours"].astype(float)
    return closed.reset_index(drop=True)


def run_descriptives_and_outliers(closed):
    vals = closed["resolution_hours"].to_numpy(dtype=float)
    n = len(vals)
    mean = float(np.mean(vals))
    median = float(np.median(vals))
    std_sample = float(np.std(vals, ddof=1))
    std_pop = float(np.std(vals, ddof=0))
    skew = float(closed["resolution_hours"].skew())
    q1 = float(np.percentile(vals, 25))
    q3 = float(np.percentile(vals, 75))
    iqr = q3 - q1

    desc_rows = [
        ("n", n),
        ("mean", round(mean, 4)),
        ("median", round(median, 4)),
        ("std_sample", round(std_sample, 4)),
        ("std_population", round(std_pop, 4)),
        ("skew", round(skew, 4)),
        ("q1", round(q1, 4)),
        ("q3", round(q3, 4)),
    ]
    pd.DataFrame(desc_rows, columns=["metric", "value"]).to_csv("outputs/descriptives.csv", index=False)

    outlier_rows = []
    for mult in [1.0, 1.5, 3.0]:
        upper = q3 + mult * iqr
        lower = q1 - mult * iqr
        cnt = int(np.sum((vals > upper) | (vals < lower)))
        outlier_rows.append({"method": "iqr", "parameter": mult, "count": cnt})

    z_cnt = int(np.sum(np.abs((vals - mean) / std_pop) > 3.0))
    outlier_rows.append({"method": "z_score", "parameter": 3, "count": z_cnt})
    pd.DataFrame(outlier_rows).to_csv("outputs/outliers.csv", index=False)

    return mean, std_pop, skew


def run_sampling_and_clt(closed, pop_mean, pop_sd, pop_skew):
    pop_shares = closed["city"].value_counts(normalize=True)
    all_cities = pop_shares.index

    srs = closed.sample(400, random_state=7)
    stratified = closed.groupby("city", group_keys=False).sample(frac=400 / len(closed), random_state=7)
    convenience = closed.sort_values(["city", "ticket_id"]).head(400)

    sampling_rows = []
    for name, sample_df in [("srs", srs), ("stratified", stratified), ("convenience", convenience)]:
        mean_err = abs(float(sample_df["resolution_hours"].mean()) - pop_mean)
        s_shares = sample_df["city"].value_counts(normalize=True).reindex(all_cities, fill_value=0.0)
        tvd = 0.5 * float((s_shares - pop_shares).abs().sum())
        sampling_rows.append({
            "method": name,
            "n": len(sample_df),
            "mean_error": round(mean_err, 6),
            "city_tvd": round(tvd, 6),
        })
    pd.DataFrame(sampling_rows).to_csv("outputs/sampling.csv", index=False)

    values = closed["resolution_hours"].to_numpy(dtype=float)
    rng = np.random.default_rng(42)
    sample_means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
    emp_sd = float(np.std(sample_means, ddof=1))
    theo_se = pop_sd / math.sqrt(50)
    clt_out = {
        "empirical_sd_of_means": round(emp_sd, 4),
        "theoretical_se": round(theo_se, 4),
        "ratio": round(emp_sd / theo_se, 4),
        "skew_of_means": round(float(pd.Series(sample_means).skew()), 4),
        "skew_of_population": round(pop_skew, 4),
    }
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt_out, f, indent=2)


def run_hypothesis_tests(closed):
    alpha = 0.05
    rows = []

    # T1: one-sample mean = 24
    vals = closed["resolution_hours"].to_numpy(dtype=float)
    n1 = len(vals)
    t1 = float((np.mean(vals) - 24.0) / (np.std(vals, ddof=1) / np.sqrt(n1)))
    df1 = n1 - 1
    p1 = float(2.0 * stats.t.sf(abs(t1), df1))
    rows.append({
        "test_id": "T1",
        "description": "One-sample t-test: H0 mean resolution_hours = 24",
        "statistic": round(t1, 4),
        "df": df1,
        "p_value": p1,
        "decision": "reject_H0" if p1 < alpha else "fail_to_reject_H0",
    })

    # T2: weekday vs weekend (Welch SE with n1 + n2 - 2 df)
    dt = pd.to_datetime(closed["created_at"])
    is_weekend = dt.dt.day_of_week >= 5
    wd = closed.loc[~is_weekend, "resolution_hours"].to_numpy(dtype=float)
    we = closed.loc[is_weekend, "resolution_hours"].to_numpy(dtype=float)
    se2 = np.sqrt(np.var(wd, ddof=1) / len(wd) + np.var(we, ddof=1) / len(we))
    t2 = float((np.mean(wd) - np.mean(we)) / se2)
    df2 = len(wd) + len(we) - 2
    p2 = float(2.0 * stats.t.sf(abs(t2), df2))
    rows.append({
        "test_id": "T2",
        "description": "Two-sample t-test: weekday vs weekend resolution_hours",
        "statistic": round(t2, 4),
        "df": df2,
        "p_value": p2,
        "decision": "reject_H0" if p2 < alpha else "fail_to_reject_H0",
    })

    # T3: paired t-test on 30 agents (hours_before - hours_after)
    agents = pd.read_csv("data/agents.csv")
    diff = (agents["hours_before"] - agents["hours_after"]).to_numpy(dtype=float)
    n3 = len(diff)
    t3 = float(np.mean(diff) / (np.std(diff, ddof=1) / np.sqrt(n3)))
    df3 = n3 - 1
    p3 = float(2.0 * stats.t.sf(abs(t3), df3))
    rows.append({
        "test_id": "T3",
        "description": "Paired t-test: agent hours_before - hours_after",
        "statistic": round(t3, 4),
        "df": df3,
        "p_value": p3,
        "decision": "reject_H0" if p3 < alpha else "fail_to_reject_H0",
    })

    # T4: one-way ANOVA across four metro cities
    metro = closed[closed["city"].isin(METRO_CITIES)]
    groups = [metro.loc[metro["city"] == c, "resolution_hours"].to_numpy(dtype=float) for c in METRO_CITIES]
    f_stat, p4 = stats.f_oneway(*groups)
    rows.append({
        "test_id": "T4",
        "description": "One-way ANOVA: resolution_hours across 4 metro cities",
        "statistic": round(float(f_stat), 4),
        "df": len(METRO_CITIES) - 1,
        "p_value": float(p4),
        "decision": "reject_H0" if p4 < alpha else "fail_to_reject_H0",
    })

    # T5: chi-square test of independence (4 metro cities vs channel)
    ct = pd.crosstab(metro["city"], metro["channel"])
    chi2, p5, dof5, _ = stats.chi2_contingency(ct)
    rows.append({
        "test_id": "T5",
        "description": "Chi-square test: 4 metro cities vs channel",
        "statistic": round(float(chi2), 4),
        "df": int(dof5),
        "p_value": float(p5),
        "decision": "reject_H0" if p5 < alpha else "fail_to_reject_H0",
    })

    pd.DataFrame(rows).to_csv("outputs/hypothesis_tests.csv", index=False)


def run_cis_and_error_rates(closed):
    ci_rows = []
    for city in METRO_CITIES:
        vals = closed.loc[closed["city"] == city, "resolution_hours"].to_numpy(dtype=float)
        n = len(vals)
        mean = float(np.mean(vals))
        s = float(np.std(vals, ddof=1))
        t_crit = float(stats.t.ppf(0.975, n - 1))
        margin = t_crit * s / math.sqrt(n)
        ci_rows.append({
            "city": city,
            "n": n,
            "mean": round(mean, 4),
            "ci_low": round(mean - margin, 4),
            "ci_high": round(mean + margin, 4),
        })
    pd.DataFrame(ci_rows).to_csv("outputs/confidence_intervals.csv", index=False)

    base_vals = closed["resolution_hours"].to_numpy(dtype=float)
    base_mean = float(np.mean(base_vals))
    err_rows = []
    for true_mean, sample_size in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        shifted = base_vals - base_mean + true_mean
        rng = np.random.default_rng(11)
        t_crit = float(stats.t.ppf(0.975, sample_size - 1))
        rejects = 0
        for _ in range(2000):
            samp = rng.choice(shifted, size=sample_size, replace=True)
            se = np.std(samp, ddof=1) / math.sqrt(sample_size)
            t_stat = (np.mean(samp) - 24.0) / se
            if abs(t_stat) > t_crit:
                rejects += 1
        err_rows.append({
            "true_mean": true_mean,
            "sample_size": sample_size,
            "rejection_rate": round(rejects / 2000.0, 4),
        })
    pd.DataFrame(err_rows).to_csv("outputs/error_rates.csv", index=False)


def main():
    os.makedirs("outputs", exist_ok=True)
    closed = load_closed_tickets()
    pop_mean, pop_sd, pop_skew = run_descriptives_and_outliers(closed)
    run_sampling_and_clt(closed, pop_mean, pop_sd, pop_skew)
    run_hypothesis_tests(closed)
    run_cis_and_error_rates(closed)
    print("Part C statistics written to outputs/.")


if __name__ == "__main__":
    main()
