"""Part B Tasks 1 & 2: Build data/care.db from schema.sql, load clean CSVs, and verify constraints."""
import os
import sqlite3

import pandas as pd

DB_PATH = "data/care.db"


def get_connection(db_path=DB_PATH):
    con = sqlite3.connect(db_path)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def build_database():
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    con = get_connection()
    with open("schema.sql", encoding="utf-8") as f:
        con.executescript(f.read())
    con.execute("PRAGMA foreign_keys = ON")

    plans = pd.read_csv("data/plans.csv")
    plans.to_sql("plans", con, if_exists="append", index=False)

    subs = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
    subs_rows = []
    for _, r in subs.iterrows():
        subs_rows.append((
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
            r["signup_date"] if r["signup_date"] != "" else None,
            r["cancellation_reason"] if r["cancellation_reason"] != "" else None,
            int(r["retention_offer_declined"]),
            int(r["churned"]),
        ))
    con.executemany(
        """INSERT INTO subscribers (
            subscriber_id, name, phone, city, plan_id, contract, tenure_months,
            monthly_charges_inr, support_calls_30d, autopay, signup_date,
            cancellation_reason, retention_offer_declined, churned
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        subs_rows,
    )

    agents = pd.read_csv("data/agents.csv")
    agents.to_sql("agents", con, if_exists="append", index=False)

    tickets = pd.read_csv("data/clean/tickets.csv", dtype=str, keep_default_na=False)
    ticket_rows = []
    for _, r in tickets.iterrows():
        ticket_rows.append((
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
        ))
    con.executemany(
        """INSERT INTO tickets (
            ticket_id, subscriber_id, created_at, category, channel,
            priority, city, agent_id, resolution_hours, text
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        ticket_rows,
    )

    usage = pd.read_csv("data/clean/monthly_usage.csv")
    usage.to_sql("monthly_usage", con, if_exists="append", index=False)

    con.commit()

    tables = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]
    counts = []
    for t in tables:
        n = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        counts.append({"table": t, "rows": n})
    pd.DataFrame(counts).to_csv("outputs/db_counts.csv", index=False)
    con.close()
    return counts


def run_constraint_tests():
    con = get_connection()
    existing_phone = con.execute("SELECT phone FROM subscribers WHERE subscriber_id = 'S0001'").fetchone()[0]
    results = []

    tests = [
        (
            "fk_unknown_plan",
            """INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months,
               monthly_charges_inr, support_calls_30d, autopay, retention_offer_declined, churned)
               VALUES ('S9901', 'Test User', '9999900001', 'Delhi', 'P99', 'month-to-month', 12, 299, 0, 1, 0, 0)""",
        ),
        (
            "pk_duplicate",
            """INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months,
               monthly_charges_inr, support_calls_30d, autopay, retention_offer_declined, churned)
               VALUES ('S0001', 'Test User', '9999900002', 'Delhi', 'P01', 'month-to-month', 12, 299, 0, 1, 0, 0)""",
        ),
        (
            "unique_phone",
            f"""INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months,
                monthly_charges_inr, support_calls_30d, autopay, retention_offer_declined, churned)
                VALUES ('S9903', 'Test User', '{existing_phone}', 'Delhi', 'P01', 'month-to-month', 12, 299, 0, 1, 0, 0)""",
        ),
        (
            "not_null_name",
            """INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months,
               monthly_charges_inr, support_calls_30d, autopay, retention_offer_declined, churned)
               VALUES ('S9904', NULL, '9999900004', 'Delhi', 'P01', 'month-to-month', 12, 299, 0, 1, 0, 0)""",
        ),
        (
            "fk_unknown_subscriber",
            """INSERT INTO tickets (ticket_id, subscriber_id, created_at, category, channel,
               priority, city, agent_id, resolution_hours, text)
               VALUES ('T9999', 'S9999', '2026-10-01T10:00:00', 'billing', 'app', 'Low', 'Delhi', 'A01', 5.0, 'test')""",
        ),
    ]

    for name, sql in tests:
        con.execute("SAVEPOINT sp_test")
        try:
            con.execute(sql)
            results.append({"test": name, "raised": False, "message": ""})
        except sqlite3.IntegrityError as exc:
            results.append({"test": name, "raised": True, "message": str(exc)})
        finally:
            con.execute("ROLLBACK TO sp_test")
            con.execute("RELEASE sp_test")

    # Sixth test: defaults
    con.execute("SAVEPOINT sp_defaults")
    con.execute(
        """INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months,
           monthly_charges_inr, autopay, retention_offer_declined, churned)
           VALUES ('S9906', 'Default User', '9999900006', 'Delhi', 'P01', 'month-to-month', 12, 299, 1, 0, 0)"""
    )
    row = con.execute(
        "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9906'"
    ).fetchone()
    con.execute("ROLLBACK TO sp_defaults")
    con.execute("RELEASE sp_defaults")
    results.append({
        "test": "defaults",
        "raised": False,
        "message": f"country={row[0]};support_calls_30d={row[1]}",
    })

    con.close()
    pd.DataFrame(results).to_csv("outputs/constraint_tests.csv", index=False)
    return results


if __name__ == "__main__":
    counts = build_database()
    tests = run_constraint_tests()
    print("DB counts:", counts)
    print("Constraint tests:", tests)
