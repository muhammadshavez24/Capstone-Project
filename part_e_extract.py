"""Part E1 Validated Ticket Extraction: retry with feedback and measure trade-offs."""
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


def extract(ticket_id, text, max_attempts):
    """Extract structured fields with up to max_attempts retries using feedback above MESSAGE."""
    feedback = ""
    total_chars = 0
    last_reason = ""
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        assert prompt.splitlines()[-1].startswith("MESSAGE: "), "MESSAGE must be the last line"
        total_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            parsed = parse(raw)
        except ValueError as exc:
            last_reason = "parse"
            feedback = f"Your previous response was invalid: {exc}"
            continue

        problems = check(parsed)
        if problems:
            last_reason = "validation"
            feedback = f"Your previous response was invalid: {'; '.join(problems)}"
            continue

        return {
            "ticket_id": ticket_id,
            "status": "accepted",
            "attempts": attempt,
            "failure_reason": "",
            "issue_type": parsed["issue_type"],
            "urgency": parsed["urgency"],
            "calls": attempt,
            "prompt_chars": total_chars,
        }

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_reason,
        "issue_type": "",
        "urgency": "",
        "calls": max_attempts,
        "prompt_chars": total_chars,
    }


def main():
    os.makedirs("outputs", exist_ok=True)
    tickets = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(300).reset_index(drop=True)

    raw_texts = tickets["text"].astype(str).tolist()
    cleaned_texts = [clean_for_prompt(t) for t in raw_texts]
    chars_before = sum(len(t) for t in raw_texts)
    chars_after = sum(len(t) for t in cleaned_texts)
    cleaning_stats = {
        "chars_before": chars_before,
        "chars_after": chars_after,
        "reduction_pct": round(100.0 * (chars_before - chars_after) / chars_before, 2),
    }
    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump(cleaning_stats, f, indent=2)

    tradeoff_rows = []
    results_at_2 = None
    for max_att in [1, 2, 3]:
        res = [
            extract(row["ticket_id"], clean_txt, max_att)
            for (_, row), clean_txt in zip(tickets.iterrows(), cleaned_texts)
        ]
        accepted = sum(1 for r in res if r["status"] == "accepted")
        rejected = len(res) - accepted
        total_calls = sum(r["calls"] for r in res)
        total_chars = sum(r["prompt_chars"] for r in res)
        tradeoff_rows.append({
            "max_attempts": max_att,
            "accepted": accepted,
            "rejected": rejected,
            "mean_attempts": round(total_calls / len(res), 4),
            "prompt_chars": total_chars,
        })
        if max_att == 2:
            results_at_2 = res

    pd.DataFrame(tradeoff_rows).to_csv("outputs/extraction_tradeoff.csv", index=False)

    res_df = pd.DataFrame(results_at_2)[
        ["ticket_id", "status", "attempts", "failure_reason", "issue_type", "urgency"]
    ]
    res_df.to_csv("outputs/extraction_results.csv", index=False)

    merged = res_df.merge(tickets[["ticket_id", "category"]], on="ticket_id")
    acc_df = merged[merged["status"] == "accepted"].copy()
    acc_df["expected_issue"] = acc_df["category"].map(CATEGORY_MAP)
    agreement = float((acc_df["issue_type"] == acc_df["expected_issue"]).mean())
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump({"accepted": int(len(acc_df)), "issue_type_agreement": round(agreement, 4)}, f, indent=2)

    print("prompt_cleaning.json:", cleaning_stats)
    print(pd.DataFrame(tradeoff_rows).to_string(index=False))


if __name__ == "__main__":
    main()
