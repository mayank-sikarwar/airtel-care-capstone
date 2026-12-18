import json
import os
import pandas as pd

URGENCY_ORDER = {"urgent": 0, "normal": 1, "low": 2}
BAND_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def main():
    os.makedirs("outputs", exist_ok=True)
    ext = pd.read_csv("outputs/extraction_results.csv")
    ext = ext[ext["status"] == "accepted"].copy()

    tickets = pd.read_csv("data/clean/tickets.csv")[["ticket_id", "created_at"]]
    scores = pd.read_csv("outputs/churn_scores.csv")[["subscriber_id", "risk_band", "churn_probability", "churned"]]

    df = ext.merge(tickets, on="ticket_id", how="left").merge(scores, on="subscriber_id", how="left")
    df["_u_rank"] = df["urgency"].map(URGENCY_ORDER)
    df["_b_rank"] = df["risk_band"].map(BAND_ORDER)

    # Urgency only queue (top 25)
    q_urg = df.sort_values(["_u_rank", "created_at", "ticket_id"]).head(25)

    # Risk aware queue (top 25)
    q_risk = df.sort_values(["_u_rank", "_b_rank", "created_at", "ticket_id"]).head(25)

    cols = ["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]
    q_risk[cols].to_csv("outputs/priority_queue.csv", index=False)

    base_rate = float(scores["churned"].mean())
    urg_subs = q_urg.drop_duplicates("subscriber_id")
    risk_subs = q_risk.drop_duplicates("subscriber_id")

    urg_rate = float(urg_subs["churned"].mean())
    risk_rate = float(risk_subs["churned"].mean())
    lift = risk_rate / base_rate if base_rate > 0 else 0.0

    eval_data = {
        "base_churn_rate": round(base_rate, 4),
        "urgency_only_distinct_subscribers": int(len(urg_subs)),
        "urgency_only_churn_rate": round(urg_rate, 4),
        "risk_aware_distinct_subscribers": int(len(risk_subs)),
        "risk_aware_churn_rate": round(risk_rate, 4),
        "risk_aware_lift": round(lift, 2),
        "urgency_only_low_band_tickets": int((q_urg["risk_band"] == "Low").sum()),
    }
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(eval_data, f, indent=2)

    print("priority_queue.csv top 3:")
    print(q_risk[cols].head(3).to_string(index=False))
    print("\nqueue_evaluation.json:")
    print(json.dumps(eval_data, indent=2))


if __name__ == "__main__":
    main()
