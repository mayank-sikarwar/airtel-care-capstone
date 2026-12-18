import json
import os
import re
import pandas as pd
from mock_llm import mock_extract
from contract import build_extract_prompt, check_contract


def clean_text(text):
    return " ".join(str(text).strip().split())


def extract_with_retries(ticket_id, text, max_attempts):
    err = None
    for attempt in range(1, max_attempts + 1):
        prompt = build_extract_prompt(text, retry_error=err if attempt > 1 else None)
        raw = mock_extract(prompt, ticket_id, attempt)
        data, fail_reason, err_msg = check_contract(raw)
        if data is not None:
            return data, attempt, None
        err = err_msg
    return None, max_attempts, fail_reason


def expected_issue(category):
    if category == "billing":
        return "billing"
    if category == "cancellation":
        return "cancellation"
    if category in ("router", "sim", "roaming"):
        return "technical"
    return "other"


def main():
    os.makedirs("outputs", exist_ok=True)
    tickets = pd.read_csv("data/clean/tickets.csv").head(300).copy()

    # Prompt cleaning measurement
    chars_before = int(tickets["text"].astype(str).str.len().sum())
    tickets["clean_text"] = tickets["text"].map(clean_text)
    chars_after = int(tickets["clean_text"].astype(str).str.len().sum())
    reduction_pct = round(100.0 * (chars_before - chars_after) / chars_before, 2)
    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump({
            "chars_before": chars_before,
            "chars_after": chars_after,
            "reduction_pct": reduction_pct,
        }, f, indent=2)

    # Trade-off across max_attempts = 1, 2, 3
    tradeoff_rows = []
    results_2 = []
    for max_att in (1, 2, 3):
        accepted = 0
        rejected = 0
        total_calls = 0
        for _, row in tickets.iterrows():
            data, attempts, fail_reason = extract_with_retries(row["ticket_id"], row["clean_text"], max_att)
            total_calls += attempts
            if data is not None:
                accepted += 1
            else:
                rejected += 1
            if max_att == 2:
                rec = {
                    "ticket_id": row["ticket_id"],
                    "subscriber_id": row["subscriber_id"],
                    "category": row["category"],
                    "status": "accepted" if data is not None else "rejected",
                    "attempts": attempts,
                    "failure_reason": "" if data is not None else fail_reason,
                    "issue_type": data["issue_type"] if data is not None else "",
                    "urgency": data["urgency"] if data is not None else "",
                    "product": data["product"] if data is not None and data["product"] else "",
                    "refund_requested": data["refund_requested"] if data is not None else "",
                    "amount_inr": data["amount_inr"] if data is not None and data["amount_inr"] is not None else "",
                }
                results_2.append(rec)

        tradeoff_rows.append({
            "max_attempts": max_att,
            "accepted": accepted,
            "rejected": rejected,
            "acceptance_rate_pct": round(100.0 * accepted / len(tickets), 2),
            "total_calls": total_calls,
        })

    pd.DataFrame(tradeoff_rows).to_csv("outputs/extraction_tradeoff.csv", index=False)
    res_df = pd.DataFrame(results_2)
    res_df.to_csv("outputs/extraction_results.csv", index=False)

    # Quality check on accepted rows (max_attempts = 2)
    acc = res_df[res_df["status"] == "accepted"]
    agree = sum(1 for _, r in acc.iterrows() if r["issue_type"] == expected_issue(r["category"]))
    quality = {
        "accepted": int(len(acc)),
        "rejected": int((res_df["status"] == "rejected").sum()),
        "issue_type_agreement": round(agree / len(acc), 4) if len(acc) else 0.0,
    }
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump(quality, f, indent=2)

    print("extraction_tradeoff.csv:")
    print(pd.DataFrame(tradeoff_rows).to_string(index=False))
    print("\nquality:", quality)


if __name__ == "__main__":
    main()
