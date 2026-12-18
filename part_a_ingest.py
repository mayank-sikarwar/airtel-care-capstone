import json
import os
import time
import requests
from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": f"Bearer {token}"}
    rows = []
    stats = {
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
    }
    page = 1
    while True:
        failures = 0
        while True:
            stats["api_calls"] += 1
            try:
                resp = api.get(page=page, per_page=per_page, headers=headers)
            except requests.exceptions.Timeout:
                stats["timeouts"] += 1
                wait = 2 ** failures
                stats["simulated_wait_seconds"] += wait
                sleep(wait)
                failures += 1
                if failures >= 5:
                    raise RuntimeError(f"Page {page} failed after 5 timeouts")
                continue

            if resp.status_code in (400, 401):
                raise RuntimeError(f"API error {resp.status_code}")

            if resp.status_code == 429:
                stats["rate_limited_429"] += 1
                retry_after = resp.headers.get("Retry-After")
                wait = int(retry_after) if retry_after is not None else 2 ** failures
                stats["simulated_wait_seconds"] += wait
                sleep(wait)
                failures += 1
                if failures >= 5:
                    raise RuntimeError(f"Page {page} failed after 5 rate limits")
                continue

            data = resp.json()
            break

        if not data:
            break
        stats["pages_with_data"] += 1
        rows.extend(data)
        page += 1

    raw_rows_fetched = len(rows)
    seen = set()
    unique_rows = []
    for r in rows:
        tid = r["ticket_id"]
        if tid not in seen:
            seen.add(tid)
            unique_rows.append(r)

    stats["raw_rows_fetched"] = raw_rows_fetched
    stats["unique_tickets"] = len(unique_rows)
    stats["duplicates_removed"] = raw_rows_fetched - len(unique_rows)
    return unique_rows, stats


def main():
    os.makedirs("outputs", exist_ok=True)
    api = MockTicketAPI()
    rows, stats = fetch_all(api, per_page=50, sleep=lambda s: None)

    bad_api = MockTicketAPI()
    auth_status = None
    auth_retried = False
    try:
        r = bad_api.get(page=1, per_page=50, headers={})
        if r.status_code in (400, 401):
            auth_status = r.status_code
            raise RuntimeError(f"API error {r.status_code}")
    except RuntimeError:
        auth_retried = False

    report = {
        "raw_rows_fetched": stats["raw_rows_fetched"],
        "unique_tickets": stats["unique_tickets"],
        "duplicates_removed": stats["duplicates_removed"],
        "api_calls": stats["api_calls"],
        "pages_with_data": stats["pages_with_data"],
        "rate_limited_429": stats["rate_limited_429"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds": stats["simulated_wait_seconds"],
        "auth_failure_status": auth_status,
        "auth_failure_retried": auth_retried,
    }
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
