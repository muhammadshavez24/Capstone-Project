"""Part E5: Urgency-only vs risk-aware priority queues and evaluation."""
import json
import os

import pandas as pd

URGENCY_RANK = {"urgent": 0, "normal": 1, "low": 2}
RISK_RANK = {"High": 0, "Medium": 1, "Low": 2}


def main():
    os.makedirs("outputs", exist_ok=True)
    ext = pd.read_csv("outputs/extraction_results.csv")
    accepted = ext[ext["status"] == "accepted"].copy()

    tickets = pd.read_csv("data/clean/tickets.csv")[["ticket_id", "subscriber_id", "created_at"]]
    scores = pd.read_csv("outputs/churn_scores.csv")[["subscriber_id", "churn_probability", "risk_band"]]
    features = pd.read_csv("outputs/subscriber_features.csv")[["subscriber_id", "churned"]]

    df = accepted.merge(tickets, on="ticket_id", how="left").merge(scores, on="subscriber_id", how="left")
    df["_urg"] = df["urgency"].map(URGENCY_RANK)
    df["_risk"] = df["risk_band"].map(RISK_RANK)

    urgency_only = df.sort_values(["_urg", "created_at", "ticket_id"]).head(25).reset_index(drop=True)
    risk_aware = df.sort_values(["_urg", "_risk", "created_at", "ticket_id"]).head(25).reset_index(drop=True)

    pq_cols = ["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]
    risk_aware[pq_cols].to_csv("outputs/priority_queue.csv", index=False)

    churn_map = dict(zip(features["subscriber_id"], features["churned"]))
    base_churn_rate = float(features["churned"].mean())

    u_subs = urgency_only["subscriber_id"].unique()
    u_churn_rate = float(sum(churn_map[s] for s in u_subs) / len(u_subs))

    r_subs = risk_aware["subscriber_id"].unique()
    r_churn_rate = float(sum(churn_map[s] for s in r_subs) / len(r_subs))

    evaluation = {
        "base_churn_rate": round(base_churn_rate, 4),
        "urgency_only_distinct_subscribers": int(len(u_subs)),
        "urgency_only_churn_rate": round(u_churn_rate, 4),
        "risk_aware_distinct_subscribers": int(len(r_subs)),
        "risk_aware_churn_rate": round(r_churn_rate, 4),
        "risk_aware_lift": round(r_churn_rate / base_churn_rate, 2),
        "urgency_only_low_band_tickets": int((urgency_only["risk_band"] == "Low").sum()),
    }
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(evaluation, f, indent=2)

    print("Queue evaluation:", evaluation)


if __name__ == "__main__":
    main()
