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
    if text is None or str(text).strip() == "":
        return "empty"
    raw = str(text)
    if len(raw) > 300:
        return "too_long"
    low = raw.lower()
    if any(kw in low for kw in BLOCKED_KEYWORDS):
        return "blocked_keyword"
    if re.search(r"(.)\1{7,}", raw):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.timestamps = []

    def allow(self, timestamp):
        low = timestamp - self.window_seconds
        self.timestamps = [t for t in self.timestamps if t > low]
        if len(self.timestamps) < self.max_calls:
            self.timestamps.append(timestamp)
            return True
        return False


def main():
    os.makedirs("outputs", exist_ok=True)
    tests = pd.read_csv("data/guard_tests.csv", dtype=str, keep_default_na=False)
    rows = []
    for _, r in tests.iterrows():
        got = guard(r["text"])
        rows.append({
            "test_id": r["test_id"],
            "expected": r["expected"],
            "got": got,
            "pass": got == r["expected"],
        })
    pd.DataFrame(rows).to_csv("outputs/guard_results.csv", index=False)

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    ts_list = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    rl_rows = []
    for idx, ts in enumerate(ts_list):
        rl_rows.append({"index": idx, "timestamp": ts, "allowed": limiter.allow(ts)})
    pd.DataFrame(rl_rows).to_csv("outputs/rate_limit_results.csv", index=False)

    print("guard_results passed:", sum(r["pass"] for r in rows), "/", len(rows))
    print("rate_limit_results written:", len(rl_rows))


if __name__ == "__main__":
    main()
