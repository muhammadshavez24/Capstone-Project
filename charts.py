"""Part C Chart Contract: Agg-backend Figure-returning plotting functions (never save images)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets):
    """Return a Figure of mean resolution hours for the four metro cities."""
    closed = tickets[tickets["resolution_hours"].notna() & tickets["city"].isin(METROS)]
    means = closed.groupby("city")["resolution_hours"].mean().reindex(METROS)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(means.index, means.values, color="#1f77b4")
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Mean Resolution Hours")
    ax.set_title(f"Mean Resolution Hours Across 4 Metro Cities (Hyderabad Highest at {means['Hyderabad']:.1f}h)")
    return fig


def chart_resolution_hist(tickets):
    """Return a Figure of the resolution_hours distribution across closed tickets."""
    vals = tickets["resolution_hours"].dropna()

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(vals, bins=25, color="#2ca02c", edgecolor="white")
    ax.set_xlabel("Resolution Hours")
    ax.set_ylabel("Tickets")
    ax.set_title(f"Closed Ticket Resolution Hours (n={len(vals)}, Mean={vals.mean():.1f}h)")
    return fig


def chart_corr_heatmap(features):
    """Return a Figure of the correlation matrix of numeric columns in subscriber_features.csv."""
    num_df = features.select_dtypes(include="number")
    corr = num_df.corr()

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, ax=ax, cmap="coolwarm", center=0, fmt=".2f")
    ax.set_title(f"Subscriber Feature Correlation Matrix (n={len(features)}, {corr.shape[0]} Numeric Columns)")
    return fig
