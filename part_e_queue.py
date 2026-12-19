"""Part E5 Priority Queue: urgency-only vs risk-aware queue evaluation."""
import json
import os

import pandas as pd

URGENCY_ORDER = {"urgent": 0, "normal": 1, "low": 2}
RISK_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def main():
    os.makedirs("outputs", exist_ok=True)
    ext = pd.read_csv("outputs/extraction_results.csv")
    accepted = ext[ext["status"] == "accepted"].copy()

    tickets = pd.read_csv("data/clean/tickets.csv", usecols=["ticket_id", "subscriber_id", "created_at"])
    scores = pd.read_csv("outputs/churn_scores.csv")
    features = pd.read_csv("outputs/subscriber_features.csv", usecols=["subscriber_id", "churned"])

    df = (
        accepted.merge(tickets, on="ticket_id", how="left")
        .merge(scores, on="subscriber_id", how="left")
        .merge(features, on="subscriber_id", how="left")
    )
    df["u_rank"] = df["urgency"].map(URGENCY_ORDER)
    df["r_rank"] = df["risk_band"].map(RISK_ORDER)

    urgency_q = df.sort_values(["u_rank", "created_at", "ticket_id"]).head(25).copy()
    risk_q = df.sort_values(["u_rank", "r_rank", "created_at", "ticket_id"]).head(25).copy()

    risk_q[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]].to_csv(
        "outputs/priority_queue.csv", index=False
    )

    base_churn_rate = float(features["churned"].mean())
    urg_subs = urgency_q.drop_duplicates("subscriber_id")
    risk_subs = risk_q.drop_duplicates("subscriber_id")
    urg_rate = float(urg_subs["churned"].mean())
    risk_rate = float(risk_subs["churned"].mean())

    evaluation = {
        "base_churn_rate": round(base_churn_rate, 4),
        "urgency_only_distinct_subscribers": int(len(urg_subs)),
        "urgency_only_churn_rate": round(urg_rate, 4),
        "risk_aware_distinct_subscribers": int(len(risk_subs)),
        "risk_aware_churn_rate": round(risk_rate, 4),
        "risk_aware_lift": round(risk_rate / base_churn_rate, 2),
        "urgency_only_low_band_tickets": int((urgency_q["risk_band"] == "Low").sum()),
    }
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(evaluation, f, indent=2)

    print("queue_evaluation.json:", evaluation)


if __name__ == "__main__":
    main()
