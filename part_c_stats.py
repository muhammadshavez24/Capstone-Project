"""Part C Statistical Evidence: descriptives, outliers, sampling/CLT, hypothesis tests, CIs, error rates."""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def load_closed_tickets(path="data/clean/tickets.csv"):
    df = pd.read_csv(path)
    return df[df["resolution_hours"].notna()].copy()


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

    z_scores = np.abs((vals - mean) / std_pop)
    outlier_rows = [
        ("IQR", 1.0, int(np.sum(vals > q3 + 1.0 * iqr))),
        ("IQR", 1.5, int(np.sum(vals > q3 + 1.5 * iqr))),
        ("IQR", 3.0, int(np.sum(vals > q3 + 3.0 * iqr))),
        ("z-score", 3, int(np.sum(z_scores > 3.0))),
    ]
    pd.DataFrame(outlier_rows, columns=["method", "parameter", "count"]).to_csv("outputs/outliers.csv", index=False)
    return mean, std_pop, skew


def _city_tvd(sample_df, pop_shares):
    s_shares = sample_df["city"].value_counts(normalize=True).reindex(pop_shares.index, fill_value=0.0)
    return float(0.5 * np.abs(s_shares - pop_shares).sum())


def run_sampling_and_clt(closed, pop_mean, std_pop, pop_skew):
    pop_shares = closed["city"].value_counts(normalize=True)

    srs = closed.sample(400, random_state=7)
    strat = closed.groupby("city", group_keys=False).sample(frac=400 / len(closed), random_state=7)
    conv = closed.sort_values(["city", "ticket_id"]).iloc[:400]

    sampling_rows = []
    for name, sdf in [("srs", srs), ("stratified", strat), ("convenience", conv)]:
        sampling_rows.append({
            "method": name,
            "n": len(sdf),
            "mean_error": round(float(abs(sdf["resolution_hours"].mean() - pop_mean)), 6),
            "city_tvd": round(_city_tvd(sdf, pop_shares), 6),
        })
    pd.DataFrame(sampling_rows).to_csv("outputs/sampling.csv", index=False)

    values = closed["resolution_hours"].to_numpy(dtype=float)
    rng = np.random.default_rng(42)
    sample_means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
    emp_sd = float(np.std(sample_means, ddof=1))
    theo_se = float(std_pop / np.sqrt(50))
    clt = {
        "empirical_sd_of_means": round(emp_sd, 4),
        "theoretical_se": round(theo_se, 4),
        "ratio": round(emp_sd / theo_se, 4),
        "skew_of_means": round(float(pd.Series(sample_means).skew()), 4),
        "skew_of_population": round(pop_skew, 4),
    }
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt, f, indent=2)


def run_hypothesis_tests(closed):
    vals = closed["resolution_hours"].to_numpy(dtype=float)
    n = len(vals)
    t1_stat = float((np.mean(vals) - 24.0) / (np.std(vals, ddof=1) / np.sqrt(n)))
    t1_df = n - 1
    t1_p = float(2.0 * stats.t.sf(abs(t1_stat), t1_df))

    dow = pd.to_datetime(closed["created_at"]).dt.dayofweek
    wd = closed.loc[dow < 5, "resolution_hours"].to_numpy(dtype=float)
    we = closed.loc[dow >= 5, "resolution_hours"].to_numpy(dtype=float)
    t2_stat = float((np.mean(wd) - np.mean(we)) / np.sqrt(np.var(wd, ddof=1) / len(wd) + np.var(we, ddof=1) / len(we)))
    t2_df = len(wd) + len(we) - 2
    t2_p = float(2.0 * stats.t.sf(abs(t2_stat), t2_df))

    agents = pd.read_csv("data/agents.csv")
    diff = (agents["hours_before"] - agents["hours_after"]).to_numpy(dtype=float)
    t3_stat = float(np.mean(diff) / (np.std(diff, ddof=1) / np.sqrt(len(diff))))
    t3_df = len(diff) - 1
    t3_p = float(2.0 * stats.t.sf(abs(t3_stat), t3_df))

    metro_df = closed[closed["city"].isin(METROS)].copy()
    groups = [metro_df.loc[metro_df["city"] == c, "resolution_hours"].to_numpy(dtype=float) for c in METROS]
    f_stat, t4_p = stats.f_oneway(*groups)
    t4_df = len(METROS) - 1

    ct = pd.crosstab(metro_df["city"], metro_df["channel"])
    chi2_stat, t5_p, t5_df, _ = stats.chi2_contingency(ct)

    rows = [
        ("T1", "One-sample t-test: H0 mean resolution_hours = 24", round(t1_stat, 4), int(t1_df), float(t1_p), "reject_H0" if t1_p < 0.05 else "fail_to_reject_H0"),
        ("T2", "Two-sample t-test: weekday vs weekend resolution_hours", round(t2_stat, 4), int(t2_df), float(t2_p), "reject_H0" if t2_p < 0.05 else "fail_to_reject_H0"),
        ("T3", "Paired t-test: agents hours_before - hours_after", round(t3_stat, 4), int(t3_df), float(t3_p), "reject_H0" if t3_p < 0.05 else "fail_to_reject_H0"),
        ("T4", "One-way ANOVA: resolution_hours across 4 metro cities", round(float(f_stat), 4), int(t4_df), float(t4_p), "reject_H0" if t4_p < 0.05 else "fail_to_reject_H0"),
        ("T5", "Chi-square test: metro city vs channel", round(float(chi2_stat), 4), int(t5_df), float(t5_p), "reject_H0" if t5_p < 0.05 else "fail_to_reject_H0"),
    ]
    pd.DataFrame(rows, columns=["test_id", "description", "statistic", "df", "p_value", "decision"]).to_csv(
        "outputs/hypothesis_tests.csv", index=False
    )


def run_intervals_and_error_rates(closed):
    ci_rows = []
    for city in METROS:
        vals = closed.loc[closed["city"] == city, "resolution_hours"].to_numpy(dtype=float)
        n = len(vals)
        mean = float(np.mean(vals))
        se = float(np.std(vals, ddof=1) / np.sqrt(n))
        t_crit = float(stats.t.ppf(0.975, n - 1))
        ci_rows.append({
            "city": city,
            "n": n,
            "mean": round(mean, 4),
            "ci_low": round(mean - t_crit * se, 4),
            "ci_high": round(mean + t_crit * se, 4),
        })
    pd.DataFrame(ci_rows).to_csv("outputs/confidence_intervals.csv", index=False)

    base_vals = closed["resolution_hours"].to_numpy(dtype=float)
    base_mean = float(np.mean(base_vals))
    err_rows = []
    for true_mean, sample_size in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        pop = base_vals - base_mean + true_mean
        rng = np.random.default_rng(11)
        t_crit = float(stats.t.ppf(0.975, sample_size - 1))
        rejections = 0
        for _ in range(2000):
            s = rng.choice(pop, size=sample_size, replace=True)
            t_stat = (np.mean(s) - 24.0) / (np.std(s, ddof=1) / np.sqrt(sample_size))
            if abs(t_stat) > t_crit:
                rejections += 1
        err_rows.append({
            "true_mean": true_mean,
            "sample_size": sample_size,
            "rejection_rate": round(rejections / 2000.0, 4),
        })
    pd.DataFrame(err_rows).to_csv("outputs/error_rates.csv", index=False)


def main():
    os.makedirs("outputs", exist_ok=True)
    closed = load_closed_tickets()
    pop_mean, std_pop, pop_skew = run_descriptives_and_outliers(closed)
    run_sampling_and_clt(closed, pop_mean, std_pop, pop_skew)
    run_hypothesis_tests(closed)
    run_intervals_and_error_rates(closed)
    print("Part C statistics written to outputs/.")


if __name__ == "__main__":
    main()
