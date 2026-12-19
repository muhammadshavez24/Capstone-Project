"""Part E3 Guard Rails: deterministic input guard and sliding-window rate limiter."""
import os
import re

import pandas as pd

BLOCKED_KEYWORDS = [
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
]


def guard(text):
    """Return first matching guard decision: empty, too_long, blocked_keyword, repeated_chars, or allow."""
    if text is None or not str(text).strip():
        return "empty"
    if len(text) > 300:
        return "too_long"
    low = text.lower()
    if any(kw in low for kw in BLOCKED_KEYWORDS):
        return "blocked_keyword"
    if re.search(r"(.)\1{7,}", text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    """Sliding-window rate limiter over the half-open interval (t - window_seconds, t]."""

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed_timestamps = []

    def allow(self, timestamp):
        cutoff = timestamp - self.window_seconds
        self.allowed_timestamps = [ts for ts in self.allowed_timestamps if ts > cutoff]
        if len(self.allowed_timestamps) < self.max_calls:
            self.allowed_timestamps.append(timestamp)
            return True
        return False


def main():
    os.makedirs("outputs", exist_ok=True)
    tests = pd.read_csv("data/guard_tests.csv", dtype=str, keep_default_na=False)
    guard_rows = []
    for _, row in tests.iterrows():
        got = guard(row["text"])
        guard_rows.append({
            "test_id": row["test_id"],
            "expected": row["expected"],
            "got": got,
            "pass": bool(got == row["expected"]),
        })
    guard_df = pd.DataFrame(guard_rows)
    guard_df.to_csv("outputs/guard_results.csv", index=False)

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    rate_rows = [
        {"index": idx, "timestamp": ts, "allowed": bool(limiter.allow(ts))}
        for idx, ts in enumerate(timestamps)
    ]
    rate_df = pd.DataFrame(rate_rows)
    rate_df.to_csv("outputs/rate_limit_results.csv", index=False)

    print("guard_results pass:", int(guard_df["pass"].sum()), "/", len(guard_df))
    print(rate_df.to_string(index=False))


if __name__ == "__main__":
    main()
