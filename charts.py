"""Part C Task 5: Reusable matplotlib chart functions (Agg backend, no files saved)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets):
    """Bar chart of mean closed resolution hours across the four metro cities."""
    closed = tickets[tickets["resolution_hours"].notna()].copy()
    closed["resolution_hours"] = closed["resolution_hours"].astype(float)
    means = (
        closed[closed["city"].isin(METRO_CITIES)]
        .groupby("city")["resolution_hours"]
        .mean()
        .reindex(METRO_CITIES)
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(means.index, means.values, color=["#2b6cb0", "#4a5568", "#c53030", "#4a5568"])
    ax.set_ylim(0, max(means.values) * 1.18)
    ax.set_ylabel("Mean resolution hours")
    ax.set_xlabel("City")
    top_city = means.idxmax()
    low_city = means.idxmin()
    ax.set_title(
        f"{top_city} averages {means[top_city]:.1f}h vs {low_city} {means[low_city]:.1f}h across {int(closed[closed['city'].isin(METRO_CITIES)].shape[0])} metro tickets"
    )
    return fig


def chart_resolution_hist(tickets):
    """Histogram of closed ticket resolution hours."""
    vals = tickets["resolution_hours"].dropna().astype(float)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(vals, bins=25, color="#2b6cb0", edgecolor="white")
    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Ticket count")
    ax.set_title(
        f"Closed tickets (n={len(vals)}) skew right: mean {vals.mean():.1f}h vs median {vals.median():.1f}h"
    )
    return fig


def chart_corr_heatmap(features):
    """Correlation heatmap of numeric columns in subscriber_features.csv."""
    num = features.select_dtypes(include="number").copy()
    corr = num.corr()
    churn_corr = corr["churned"].drop("churned")
    top_feat = churn_corr.abs().idxmax()
    top_val = churn_corr[top_feat]
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, annot_kws={"size": 7})
    ax.set_title(f"Feature correlations (n={len(features)}): strongest churn link {top_feat} ({top_val:+.2f})")
    return fig
