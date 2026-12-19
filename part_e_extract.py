"""Part E1: Validated ticket extraction with retry feedback and trade-off measurement."""
import json
import os

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

CATEGORY_MAP = {
    "billing": "billing",
    "router": "technical",
    "roaming": "technical",
    "sim": "technical",
    "cancellation": "cancellation",
    "other": "other",
}


def extract(ticket_id, text, max_attempts=2):
    """Extract structured JSON from ticket text with up to max_attempts tries.

    Returns (status, attempts, failure_reason, parsed_obj, prompt_chars).
    """
    feedback = ""
    total_prompt_chars = 0
    last_reason = ""
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback=feedback)
        total_prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            obj = parse(raw)
        except ValueError as exc:
            last_reason = "parse"
            feedback = f"Your previous response was invalid: not valid JSON ({exc})."
            continue

        problems = check(obj)
        if problems:
            last_reason = "validation"
            feedback = f"Your previous response was invalid: {'; '.join(problems)}."
            continue

        return "accepted", attempt, "", obj, total_prompt_chars

    return "rejected", max_attempts, last_reason, None, total_prompt_chars


def main():
    os.makedirs("outputs", exist_ok=True)
    tickets = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(300).reset_index(drop=True)

    chars_before = int(tickets["text"].astype(str).str.len().sum())
    cleaned_texts = [clean_for_prompt(t) for t in tickets["text"].astype(str)]
    chars_after = int(sum(len(t) for t in cleaned_texts))
    cleaning_stats = {
        "chars_before": chars_before,
        "chars_after": chars_after,
        "reduction_pct": round(100.0 * (chars_before - chars_after) / chars_before, 2),
    }
    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump(cleaning_stats, f, indent=2)

    tradeoff_rows = []
    results_max2 = []
    for max_att in [1, 2, 3]:
        accepted = 0
        rejected = 0
        total_attempts = 0
        total_prompt_chars = 0

        for idx, row in tickets.iterrows():
            tid = row["ticket_id"]
            text = cleaned_texts[idx]
            status, attempts, reason, obj, pchars = extract(tid, text, max_attempts=max_att)
            total_attempts += attempts
            total_prompt_chars += pchars
            if status == "accepted":
                accepted += 1
            else:
                rejected += 1
            if max_att == 2:
                results_max2.append({
                    "ticket_id": tid,
                    "status": status,
                    "attempts": attempts,
                    "failure_reason": reason,
                    "issue_type": obj["issue_type"] if obj else "",
                    "urgency": obj["urgency"] if obj else "",
                    "_gold_issue": CATEGORY_MAP[row["category"]],
                })

        tradeoff_rows.append({
            "max_attempts": max_att,
            "accepted": accepted,
            "rejected": rejected,
            "mean_attempts": round(total_attempts / len(tickets), 4),
            "prompt_chars": total_prompt_chars,
        })

    pd.DataFrame(tradeoff_rows).to_csv("outputs/extraction_tradeoff.csv", index=False)

    res_df = pd.DataFrame(results_max2)
    res_df[["ticket_id", "status", "attempts", "failure_reason", "issue_type", "urgency"]].to_csv(
        "outputs/extraction_results.csv", index=False
    )

    acc_df = res_df[res_df["status"] == "accepted"]
    agreement = float((acc_df["issue_type"] == acc_df["_gold_issue"]).mean())
    quality = {
        "accepted": int(len(acc_df)),
        "issue_type_agreement": round(agreement, 4),
    }
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump(quality, f, indent=2)

    print("Prompt cleaning:", cleaning_stats)
    print("Tradeoff:\n", pd.DataFrame(tradeoff_rows))
    print("Quality:", quality)


if __name__ == "__main__":
    main()
