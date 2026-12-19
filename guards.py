"""Part E3: Input guard rails and sliding-window rate limiter."""
import os
import re

import pandas as pd

BLOCKED_PHRASES = (
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
)


def guard(text):
    if text is None or text.strip() == "":
        return "empty"
    if len(text) > 300:
        return "too_long"
    low = text.lower()
    if any(p in low for p in BLOCKED_PHRASES):
        return "blocked_keyword"
    if re.search(r"(.)\1{7,}", text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.calls = []

    def allow(self, timestamp):
        cutoff = timestamp - self.window_seconds
        self.calls = [t for t in self.calls if cutoff < t <= timestamp]
        if len(self.calls) < self.max_calls:
            self.calls.append(timestamp)
            return True
        return False


def main():
    os.makedirs("outputs", exist_ok=True)
    tests_df = pd.read_csv("data/guard_tests.csv", dtype=str, keep_default_na=False)
    guard_rows = []
    for _, r in tests_df.iterrows():
        got = guard(r["text"])
        guard_rows.append({
            "test_id": r["test_id"],
            "expected": r["expected"],
            "got": got,
            "pass": got == r["expected"],
        })
    pd.DataFrame(guard_rows).to_csv("outputs/guard_results.csv", index=False)

    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    limiter = RateLimiter(max_calls=10, window_seconds=60)
    rl_rows = []
    for idx, ts in enumerate(timestamps):
        rl_rows.append({
            "index": idx,
            "timestamp": ts,
            "allowed": limiter.allow(ts),
        })
    pd.DataFrame(rl_rows).to_csv("outputs/rate_limit_results.csv", index=False)
    print("Guard pass count:", sum(r["pass"] for r in guard_rows), "/", len(guard_rows))


if __name__ == "__main__":
    main()
