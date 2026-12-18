import os
import sqlite3
import pandas as pd


def main():
    os.makedirs("outputs", exist_ok=True)
    db_path = "data/care.db"
    if os.path.exists(db_path):
        os.remove(db_path)

    con = sqlite3.connect(db_path)
    con.execute("PRAGMA foreign_keys = ON")

    with open("schema.sql", "r", encoding="utf-8") as f:
        con.executescript(f.read())

    # Load plans
    plans = pd.read_csv("data/plans.csv")
    plans.to_sql("plans", con, if_exists="append", index=False)

    # Load subscribers (excluding bookkeeping columns)
    subs = pd.read_csv("data/clean/subscribers.csv")
    subs["autopay"] = subs["autopay"].map({"Yes": 1, "No": 0}).astype(int)
    subs_db = subs[[
        "subscriber_id", "name", "phone", "city", "plan_id", "contract",
        "tenure_months", "monthly_charges_inr", "support_calls_30d",
        "autopay", "signup_date", "cancellation_reason",
        "retention_offer_declined", "churned"
    ]].copy()
    subs_db["country"] = "India"
    subs_db.to_sql("subscribers", con, if_exists="append", index=False)

    # Load agents
    agents = pd.read_csv("data/agents.csv")
    agents.to_sql("agents", con, if_exists="append", index=False)

    # Load tickets
    tickets = pd.read_csv("data/clean/tickets.csv")
    tickets.to_sql("tickets", con, if_exists="append", index=False)

    # Load monthly_usage
    usage = pd.read_csv("data/clean/monthly_usage.csv")
    usage.to_sql("monthly_usage", con, if_exists="append", index=False)

    con.commit()

    # Write db_counts.csv
    tables = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]
    counts = []
    for t in tables:
        n = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        counts.append({"table": t, "rows": n})
    pd.DataFrame(counts).to_csv("outputs/db_counts.csv", index=False)
    print("db_counts.csv written:")
    print(pd.DataFrame(counts).to_string(index=False))

    # Constraint tests
    existing_phone = con.execute("SELECT phone FROM subscribers LIMIT 1").fetchone()[0]
    tests = [
        (
            "fk_unknown_plan",
            "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, autopay, retention_offer_declined, churned) "
            "VALUES ('S9991', 'Test User', '9000000001', 'Delhi', 'P99', 'month-to-month', 1, 299, 0, 0, 0)"
        ),
        (
            "pk_duplicate",
            "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, autopay, retention_offer_declined, churned) "
            "VALUES ('S0001', 'Test User', '9000000002', 'Delhi', 'P01', 'month-to-month', 1, 299, 0, 0, 0)"
        ),
        (
            "unique_phone",
            f"INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, autopay, retention_offer_declined, churned) "
            f"VALUES ('S9993', 'Test User', '{existing_phone}', 'Delhi', 'P01', 'month-to-month', 1, 299, 0, 0, 0)"
        ),
        (
            "not_null_name",
            "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, autopay, retention_offer_declined, churned) "
            "VALUES ('S9994', NULL, '9000000004', 'Delhi', 'P01', 'month-to-month', 1, 299, 0, 0, 0)"
        ),
        (
            "fk_unknown_subscriber",
            "INSERT INTO tickets (ticket_id, subscriber_id, created_at, category, channel, priority, city, agent_id, text) "
            "VALUES ('T9999', 'S9999', '2026-10-01T10:00:00', 'billing', 'app', 'Low', 'Delhi', 'A01', 'Test')"
        ),
    ]

    results = []
    for name, sql in tests:
        con.execute("SAVEPOINT sp")
        try:
            con.execute(sql)
            results.append({"test": name, "raised": False, "message": "did not raise"})
        except sqlite3.IntegrityError as e:
            results.append({"test": name, "raised": True, "message": str(e)})
        finally:
            con.execute("ROLLBACK TO sp")
            con.execute("RELEASE sp")

    # Test defaults
    con.execute("SAVEPOINT sp")
    con.execute(
        "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, autopay, retention_offer_declined, churned) "
        "VALUES ('S9995', 'Default User', '9000000005', 'Delhi', 'P01', 'month-to-month', 1, 299, 0, 0, 0)"
    )
    country, calls = con.execute(
        "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9995'"
    ).fetchone()
    con.execute("ROLLBACK TO sp")
    con.execute("RELEASE sp")
    results.append({"test": "defaults", "raised": False, "message": f"country={country};support_calls_30d={calls}"})

    pd.DataFrame(results).to_csv("outputs/constraint_tests.csv", index=False)
    print("\nconstraint_tests.csv written:")
    print(pd.DataFrame(results).to_string(index=False))
    con.close()


if __name__ == "__main__":
    main()
