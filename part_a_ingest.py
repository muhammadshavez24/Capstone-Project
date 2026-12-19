"""Part A Task 2: Paginated, rate-limited ticket ingestion with backoff and deduplication."""
import json
import os
import time

import requests

from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep, headers=None):
    """Fetch all pages from the ticket API with retry/backoff and deduplication.

    Returns (unique_rows, stats).
    """
    if headers is None:
        token = os.environ.get("CARE_API_TOKEN", "demo-key")
        headers = {"Authorization": f"Bearer {token}"}

    all_rows = []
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
                    raise RuntimeError(f"Page {page} failed after {consecutive_failures} consecutive timeouts")
                wait = 2 ** (consecutive_failures - 1)
                sleep(wait)
                simulated_wait_seconds += wait
                continue

            if resp.status_code in (400, 401):
                raise RuntimeError(f"API error {resp.status_code} on page {page}")

            if resp.status_code == 429:
                rate_limited_429 += 1
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    raise RuntimeError(f"Page {page} failed after {consecutive_failures} consecutive 429 responses")
                retry_after = resp.headers.get("Retry-After")
                wait = int(retry_after) if retry_after is not None else 2 ** (consecutive_failures - 1)
                sleep(wait)
                simulated_wait_seconds += wait
                continue

            if not resp.ok:
                raise RuntimeError(f"Unexpected HTTP status {resp.status_code} on page {page}")

            payload = resp.json()
            break

        if not payload:
            break

        pages_with_data += 1
        all_rows.extend(payload)
        page += 1

    seen = set()
    unique_rows = []
    for row in all_rows:
        tid = row["ticket_id"]
        if tid not in seen:
            seen.add(tid)
            unique_rows.append(row)

    stats = {
        "raw_rows_fetched": len(all_rows),
        "unique_tickets": len(unique_rows),
        "duplicates_removed": len(all_rows) - len(unique_rows),
        "api_calls": api_calls,
        "pages_with_data": pages_with_data,
        "rate_limited_429": rate_limited_429,
        "timeouts": timeouts,
        "simulated_wait_seconds": simulated_wait_seconds,
    }
    return unique_rows, stats


def test_auth_failure():
    """Call a fresh MockTicketAPI once without Authorization header through fetch_all error handling."""
    api = MockTicketAPI()
    auth_status = None
    auth_retried = False
    try:
        fetch_all(api, per_page=50, sleep=lambda s: None, headers={})
    except RuntimeError as exc:
        msg = str(exc)
        if "401" in msg:
            auth_status = 401
        auth_retried = api.calls > 1
    return auth_status, auth_retried


def main():
    os.makedirs("outputs", exist_ok=True)
    api = MockTicketAPI()
    rows, stats = fetch_all(api, per_page=50, sleep=lambda s: None)
    auth_status, auth_retried = test_auth_failure()
    stats["auth_failure_status"] = auth_status
    stats["auth_failure_retried"] = auth_retried

    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print("Ingest report written:", stats)
    return rows, stats


if __name__ == "__main__":
    main()
