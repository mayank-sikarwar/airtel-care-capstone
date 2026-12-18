# SQL rounds a half away from zero while pandas rounds it to the even digit,
# so the two engines can differ by 0.01 on an exact half.
import shutil
import sqlite3
import time
import duckdb
import numpy as np
import pandas as pd


def main():
    shutil.copy("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")

    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")

    plans = pd.read_sql_query("SELECT * FROM plans", con)
    subs = pd.read_sql_query("SELECT * FROM subscribers", con)
    tickets = pd.read_sql_query("SELECT * FROM tickets", con)
    usage = pd.read_sql_query("SELECT * FROM monthly_usage", con)

    # Unpaged q01 count
    q01_unpaged = con.execute("""
        SELECT COUNT(*) FROM subscribers
        WHERE city IN ('Delhi', 'Pune')
          AND monthly_charges_inr BETWEEN 600 AND 900
          AND name LIKE 'A%'
    """).fetchone()[0]
    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
        f.write(f"{q01_unpaged}\n")

    def close_enough(a, b):
        return bool(np.allclose(a.to_numpy(dtype=float), b.to_numpy(dtype=float), atol=0.01 + 1e-9, rtol=0))

    rec = []

    # q02 pandas
    sql_q02 = pd.read_csv("outputs/sql_q02_plan_summary.csv")
    pd_q02 = subs.merge(plans, on="plan_id").groupby("plan_id", as_index=False).agg(
        subscribers=("subscriber_id", "count"),
        avg_charges_inr=("monthly_charges_inr", "mean"),
        churn_rate_pct=("churned", lambda x: 100.0 * x.mean())
    ).sort_values("plan_id").reset_index(drop=True)
    m02 = (len(sql_q02) == len(pd_q02)
           and (sql_q02["plan_id"] == pd_q02["plan_id"]).all()
           and (sql_q02["subscribers"] == pd_q02["subscribers"]).all()
           and close_enough(sql_q02["avg_charges_inr"], pd_q02["avg_charges_inr"])
           and close_enough(sql_q02["churn_rate_pct"], pd_q02["churn_rate_pct"]))
    rec.append({"query": "q02", "engine": "pandas", "rows_sql": len(sql_q02), "rows_other": len(pd_q02), "match": m02})

    # q03 pandas
    sql_q03 = pd.read_csv("outputs/sql_q03_plan_leftjoin.csv")
    pd_q03 = plans[["plan_id", "plan_name"]].merge(
        subs.groupby("plan_id", as_index=False)["subscriber_id"].count().rename(columns={"subscriber_id": "subscribers"}),
        on="plan_id", how="left"
    )
    pd_q03["subscribers"] = pd_q03["subscribers"].fillna(0).astype(int)
    pd_q03 = pd_q03.sort_values("plan_id").reset_index(drop=True)
    m03 = len(sql_q03) == len(pd_q03) and (sql_q03["subscribers"] == pd_q03["subscribers"]).all()
    rec.append({"query": "q03", "engine": "pandas", "rows_sql": len(sql_q03), "rows_other": len(pd_q03), "match": m03})

    # q05 pandas
    sql_q05 = pd.read_csv("outputs/sql_q05_set_operations.csv")
    b = set(tickets[tickets["category"] == "billing"]["subscriber_id"])
    r = set(tickets[tickets["category"] == "router"]["subscriber_id"])
    m05 = (
        int(sql_q05.loc[0, "n_union_all"]) == len(b) + len(r)
        and int(sql_q05.loc[0, "n_union"]) == len(b | r)
        and int(sql_q05.loc[0, "n_intersect"]) == len(b & r)
        and int(sql_q05.loc[0, "n_billing_only"]) == len(b - r)
    )
    rec.append({"query": "q05", "engine": "pandas", "rows_sql": 1, "rows_other": 1, "match": m05})

    # q07 pandas + timing
    sql_q07 = pd.read_csv("outputs/sql_q07_top_per_city.csv")
    t0 = time.perf_counter()
    pd_q07 = subs.sort_values(["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True]).copy()
    pd_q07["row_num"] = pd_q07.groupby("city").cumcount() + 1
    pd_q07["rnk"] = pd_q07.groupby("city")["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    pd_q07["dense_rnk"] = pd_q07.groupby("city")["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
    pd_q07["city_avg_charges_inr"] = pd_q07.groupby("city")["monthly_charges_inr"].transform("mean")
    pd_q07 = pd_q07[pd_q07["row_num"] <= 3].sort_values(["city", "row_num"]).reset_index(drop=True)
    t_pd_q07 = time.perf_counter() - t0
    m07_pd = (len(sql_q07) == len(pd_q07)
              and (sql_q07["subscriber_id"] == pd_q07["subscriber_id"]).all()
              and (sql_q07["rnk"] == pd_q07["rnk"]).all()
              and (sql_q07["dense_rnk"] == pd_q07["dense_rnk"]).all()
              and close_enough(sql_q07["city_avg_charges_inr"], pd_q07["city_avg_charges_inr"]))
    rec.append({"query": "q07", "engine": "pandas", "rows_sql": len(sql_q07), "rows_other": len(pd_q07), "match": m07_pd})

    # q07 duckdb + timing
    q07_sql_text = """
        WITH ranked AS (
            SELECT city, subscriber_id, monthly_charges_inr,
                   ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id ASC) AS row_num,
                   RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
                   DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
                   ROUND(AVG(monthly_charges_inr) OVER (PARTITION BY city), 2) AS city_avg_charges_inr
            FROM subs
        )
        SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk, city_avg_charges_inr
        FROM ranked WHERE row_num <= 3 ORDER BY city, row_num
    """
    t0 = time.perf_counter()
    dk_q07 = duckdb.sql(q07_sql_text).df()
    t_dk_q07 = time.perf_counter() - t0
    m07_dk = (len(sql_q07) == len(dk_q07)
              and (sql_q07["subscriber_id"] == dk_q07["subscriber_id"]).all()
              and close_enough(sql_q07["city_avg_charges_inr"], dk_q07["city_avg_charges_inr"]))
    rec.append({"query": "q07", "engine": "duckdb", "rows_sql": len(sql_q07), "rows_other": len(dk_q07), "match": m07_dk})

    # q08 pandas + timing
    sql_q08 = pd.read_csv("outputs/sql_q08_usage_trend.csv")
    t0 = time.perf_counter()
    u = usage.sort_values(["subscriber_id", "month"]).copy()
    u["usage_sep_gb"] = u.groupby("subscriber_id")["data_gb"].shift(1)
    u["usage_3m_avg_gb"] = u.groupby("subscriber_id")["data_gb"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    pd_q08 = u[u["month"] == "2026-10"].copy()
    pd_q08["usage_oct_gb"] = pd_q08["data_gb"]
    pd_q08["usage_change_pct"] = 100.0 * (pd_q08["usage_oct_gb"] - pd_q08["usage_sep_gb"]) / pd_q08["usage_sep_gb"]
    pd_q08 = pd_q08.sort_values("subscriber_id").reset_index(drop=True)
    t_pd_q08 = time.perf_counter() - t0
    m08 = (len(sql_q08) == len(pd_q08)
           and close_enough(sql_q08["usage_oct_gb"], pd_q08["usage_oct_gb"])
           and close_enough(sql_q08["usage_sep_gb"], pd_q08["usage_sep_gb"])
           and close_enough(sql_q08["usage_change_pct"], pd_q08["usage_change_pct"])
           and close_enough(sql_q08["usage_3m_avg_gb"], pd_q08["usage_3m_avg_gb"]))
    rec.append({"query": "q08", "engine": "pandas", "rows_sql": len(sql_q08), "rows_other": len(pd_q08), "match": m08})

    pd.DataFrame(rec).to_csv("outputs/sql_pandas_reconciliation.csv", index=False)
    print(pd.DataFrame(rec).to_string(index=False))

    # Timings
    q07_sqlite_sql = q07_sql_text.replace("FROM subs", "FROM subscribers")
    t0 = time.perf_counter()
    pd.read_sql_query(q07_sqlite_sql, con)
    t_sq_q07 = time.perf_counter() - t0

    q08_sql = """
        WITH u AS (
            SELECT subscriber_id, month, data_gb,
                   LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month) AS prev_gb,
                   AVG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS avg_3m
            FROM monthly_usage
        )
        SELECT subscriber_id, data_gb, prev_gb,
               ROUND(100.0 * (data_gb - prev_gb) / prev_gb, 2), ROUND(avg_3m, 2)
        FROM u WHERE month = '2026-10' ORDER BY subscriber_id
    """
    t0 = time.perf_counter()
    pd.read_sql_query(q08_sql, con)
    t_sq_q08 = time.perf_counter() - t0

    t0 = time.perf_counter()
    duckdb.sql(q08_sql.replace("FROM monthly_usage", "FROM usage")).df()
    t_dk_q08 = time.perf_counter() - t0

    timings = [
        {"engine": "sqlite", "query": "q07", "seconds": round(t_sq_q07, 6)},
        {"engine": "pandas", "query": "q07", "seconds": round(t_pd_q07, 6)},
        {"engine": "duckdb", "query": "q07", "seconds": round(t_dk_q07, 6)},
        {"engine": "sqlite", "query": "q08", "seconds": round(t_sq_q08, 6)},
        {"engine": "pandas", "query": "q08", "seconds": round(t_pd_q08, 6)},
        {"engine": "duckdb", "query": "q08", "seconds": round(t_dk_q08, 6)},
    ]
    pd.DataFrame(timings).to_csv("outputs/engine_comparison.csv", index=False)
    print("\nengine_comparison.csv:")
    print(pd.DataFrame(timings).to_string(index=False))
    con.close()


if __name__ == "__main__":
    main()
