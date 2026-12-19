"""Part A Ticket Ingestion: paginated, rate-limited fetch from MockTicketAPI."""
import json
import os
import time

import requests

from mock_api import MockTicketAPI


def _raise_for_status(resp):
    """Raise RuntimeError immediately on 400/401 client/auth errors without retrying."""
    if resp.status_code in (400, 401):
        raise RuntimeError(f"HTTP {resp.status_code} error from ticket API")


def fetch_all(api, per_page=50, sleep=time.sleep):
    """Fetch all ticket pages from `api`, handling 429 Retry-After, timeouts, and deduplication."""
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": f"Bearer {token}"}

    raw_rows = []
    api_calls = 0
    pages_with_data = 0
    rate_limited_429 = 0
    timeouts = 0
    simulated_wait_seconds = 0

    page = 1
    while True:
        consecutive_failures = 0
        while True:
            api_calls += 1
            try:
                resp = api.get(page=page, per_page=per_page, headers=headers)
            except requests.exceptions.Timeout:
                timeouts += 1
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    raise RuntimeError(f"Exceeded 5 consecutive failures on page {page}")
                wait_s = 2 ** (consecutive_failures - 1)
                sleep(wait_s)
                simulated_wait_seconds += wait_s
                continue

            _raise_for_status(resp)

            if resp.status_code == 429:
                rate_limited_429 += 1
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    raise RuntimeError(f"Exceeded 5 consecutive failures on page {page}")
                retry_after = resp.headers.get("Retry-After")
                wait_s = int(retry_after) if retry_after is not None else 2 ** (consecutive_failures - 1)
                sleep(wait_s)
                simulated_wait_seconds += wait_s
                continue

            data = resp.json()
            break

        if not data:
            break

        pages_with_data += 1
        raw_rows.extend(data)
        page += 1

    seen_ids = set()
    unique_rows = []
    for row in raw_rows:
        tid = row["ticket_id"]
        if tid not in seen_ids:
            seen_ids.add(tid)
            unique_rows.append(row)

    stats = {
        "raw_rows_fetched": len(raw_rows),
        "unique_tickets": len(unique_rows),
        "duplicates_removed": len(raw_rows) - len(unique_rows),
        "api_calls": api_calls,
        "pages_with_data": pages_with_data,
        "rate_limited_429": rate_limited_429,
        "timeouts": timeouts,
        "simulated_wait_seconds": simulated_wait_seconds,
    }
    return unique_rows, stats


def main():
    os.makedirs("outputs", exist_ok=True)
    _, stats = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)

    probe_api = MockTicketAPI()
    auth_failure_status = None
    try:
        resp = probe_api.get(page=1, per_page=50, headers={})
        _raise_for_status(resp)
    except RuntimeError as exc:
        parts = str(exc).split()
        auth_failure_status = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 401
    auth_failure_retried = probe_api.calls > 1

    stats["auth_failure_status"] = auth_failure_status
    stats["auth_failure_retried"] = auth_failure_retried

    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print("ingest_report.json:", stats)


if __name__ == "__main__":
    main()
