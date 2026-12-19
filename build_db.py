"""Part B Database Builder: creates data/care.db, loads clean CSVs, and verifies constraints."""
import csv
import os
import sqlite3

import pandas as pd


def get_connection(db_path="data/care.db"):
    """Open a SQLite connection with foreign key enforcement enabled."""
    con = sqlite3.connect(db_path)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def _none_if_empty(val):
    if pd.isna(val) or str(val).strip() == "":
        return None
    return val


def load_database(con):
    """Execute schema.sql and populate all five tables from clean CSVs."""
    with open("schema.sql", encoding="utf-8") as f:
        con.executescript(f.read())
    con.execute("PRAGMA foreign_keys = ON")

    plans = pd.read_csv("data/plans.csv")
    con.executemany(
        "INSERT INTO plans (plan_id, plan_name, line, monthly_price_inr, data_cap_gb) VALUES (?, ?, ?, ?, ?)",
        plans[["plan_id", "plan_name", "line", "monthly_price_inr", "data_cap_gb"]].itertuples(index=False, name=None),
    )

    subs = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
    sub_rows = [
        (
            r["subscriber_id"],
            r["name"],
            r["phone"],
            r["city"],
            r["plan_id"],
            r["contract"],
            int(r["tenure_months"]),
            float(r["monthly_charges_inr"]),
            int(r["support_calls_30d"]),
            1 if r["autopay"] == "Yes" else 0,
            _none_if_empty(r["signup_date"]),
            _none_if_empty(r["cancellation_reason"]),
            int(r["retention_offer_declined"]),
            int(r["churned"]),
        )
        for _, r in subs.iterrows()
    ]
    con.executemany(
        """INSERT INTO subscribers (
            subscriber_id, name, phone, city, plan_id, contract, tenure_months,
            monthly_charges_inr, support_calls_30d, autopay, signup_date,
            cancellation_reason, retention_offer_declined, churned
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        sub_rows,
    )

    agents = pd.read_csv("data/agents.csv")
    con.executemany(
        "INSERT INTO agents (agent_id, agent_name, city, hours_before, hours_after) VALUES (?, ?, ?, ?, ?)",
        agents[["agent_id", "agent_name", "city", "hours_before", "hours_after"]].itertuples(index=False, name=None),
    )

    tickets = pd.read_csv("data/clean/tickets.csv", dtype=str, keep_default_na=False)
    ticket_rows = [
        (
            r["ticket_id"],
            r["subscriber_id"],
            r["created_at"],
            r["category"],
            r["channel"],
            r["priority"],
            r["city"],
            r["agent_id"],
            float(r["resolution_hours"]) if r["resolution_hours"] != "" else None,
            r["text"],
        )
        for _, r in tickets.iterrows()
    ]
    con.executemany(
        """INSERT INTO tickets (
            ticket_id, subscriber_id, created_at, category, channel,
            priority, city, agent_id, resolution_hours, text
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        ticket_rows,
    )

    usage = pd.read_csv("data/clean/monthly_usage.csv")
    con.executemany(
        "INSERT INTO monthly_usage (subscriber_id, month, data_gb) VALUES (?, ?, ?)",
        usage[["subscriber_id", "month", "data_gb"]].itertuples(index=False, name=None),
    )
    con.commit()


def write_db_counts(con):
    """Write outputs/db_counts.csv with row counts for all five tables."""
    tables = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]
    rows = [(t, con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in tables]
    with open("outputs/db_counts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["table", "rows"])
        w.writerows(rows)
    return rows


def run_constraint_tests(con):
    """Run the 6 constraint tests, rolling each back so table counts remain unchanged."""
    existing_phone = con.execute("SELECT phone FROM subscribers WHERE subscriber_id = 'S0001'").fetchone()[0]
    results = []

    sub_sql = """INSERT INTO subscribers (
        subscriber_id, name, phone, city, plan_id, contract, tenure_months,
        monthly_charges_inr, support_calls_30d, autopay, signup_date,
        cancellation_reason, retention_offer_declined, churned
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"""

    cases = [
        ("fk_unknown_plan", sub_sql, ("S9991", "Test User", "9000000001", "Delhi", "P99", "month-to-month", 12, 299.0, 0, 1, "2025-01-01", None, 0, 0)),
        ("pk_duplicate", sub_sql, ("S0001", "Test User", "9000000002", "Delhi", "P01", "month-to-month", 12, 299.0, 0, 1, "2025-01-01", None, 0, 0)),
        ("unique_phone", sub_sql, ("S9993", "Test User", existing_phone, "Delhi", "P01", "month-to-month", 12, 299.0, 0, 1, "2025-01-01", None, 0, 0)),
        ("not_null_name", sub_sql, ("S9994", None, "9000000004", "Delhi", "P01", "month-to-month", 12, 299.0, 0, 1, "2025-01-01", None, 0, 0)),
        ("fk_unknown_subscriber", "INSERT INTO tickets (ticket_id, subscriber_id, created_at, category, channel, priority, city, agent_id, resolution_hours, text) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
         ("T9999", "S9999", "2026-09-01T10:00:00", "billing", "app", "Low", "Delhi", "A01", 10.0, "test")),
    ]

    for name, sql, params in cases:
        con.execute("SAVEPOINT sp")
        try:
            con.execute(sql, params)
            results.append((name, False, "no error"))
        except sqlite3.IntegrityError as exc:
            results.append((name, True, str(exc)))
        finally:
            con.execute("ROLLBACK TO sp")
            con.execute("RELEASE sp")

    con.execute("SAVEPOINT sp_def")
    try:
        con.execute(
            """INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract, tenure_months,
                monthly_charges_inr, autopay, signup_date,
                cancellation_reason, retention_offer_declined, churned
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            ("S9996", "Default Test", "9000000006", "Delhi", "P01", "month-to-month", 12, 299.0, 1, "2025-01-01", None, 0, 0),
        )
        country, calls = con.execute(
            "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9996'"
        ).fetchone()
        results.append(("defaults", False, f"country={country};support_calls_30d={calls}"))
    finally:
        con.execute("ROLLBACK TO sp_def")
        con.execute("RELEASE sp_def")

    with open("outputs/constraint_tests.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["test", "raised", "message"])
        w.writerows(results)
    return results


def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists("data/care.db"):
        os.remove("data/care.db")

    con = get_connection("data/care.db")
    try:
        load_database(con)
        counts = write_db_counts(con)
        tests = run_constraint_tests(con)
    finally:
        con.close()

    print("db_counts.csv:", counts)
    print("constraint_tests.csv:", tests)


if __name__ == "__main__":
    main()
