import hashlib
import json
import os
import random
import re
from collections import Counter
import pandas as pd
from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import SCHEMA, validate_record, safe_int, safe_float

MISSING_TOKENS = {"", "NA", "null", "None"}


def norm_str(s):
    return " ".join(str(s).strip().split())


def clean_phone(p):
    digits = re.sub(r"\D", "", str(p))
    return digits[-10:]


def clean_contract(c):
    s = str(c).strip().lower().replace(" ", "-")
    if s == "mnth-to-month":
        return "month-to-month"
    return s


def audit_raw(raw_df, valid_plans):
    checks = []
    n = len(raw_df)
    checks.append(("rows", n))
    exact_dup = int(raw_df.duplicated().sum())
    checks.append(("exact_duplicate_rows", exact_dup))
    dedup = raw_df.drop_duplicates(keep="first")
    key_dup = int(dedup.duplicated(subset=["subscriber_id"]).sum())
    checks.append(("key_duplicate_rows_after_exact", key_dup))

    def is_miss(series):
        return series.map(lambda x: str(x).strip() in MISSING_TOKENS)

    checks.append(("missing_tenure_months", int(is_miss(raw_df["tenure_months"]).sum())))
    checks.append(("missing_monthly_charges_inr", int(is_miss(raw_df["monthly_charges_inr"]).sum())))
    checks.append(("missing_support_calls_30d", int(is_miss(raw_df["support_calls_30d"]).sum())))
    checks.append(("missing_plan_id", int(is_miss(raw_df["plan_id"]).sum())))
    checks.append(("contract_distinct_raw", int(raw_df["contract"].nunique())))
    checks.append(("city_distinct_raw", int(raw_df["city"].nunique())))

    t_vals = raw_df["tenure_months"].map(lambda x: None if str(x).strip() in MISSING_TOKENS else safe_int(x))
    c_vals = raw_df["monthly_charges_inr"].map(lambda x: None if str(x).strip() in MISSING_TOKENS else safe_float(x))
    tot_vals = raw_df["total_billed_inr"].map(lambda x: None if str(x).strip() in MISSING_TOKENS else safe_float(x))

    t_oor = sum(1 for v in t_vals if v is not None and (v < 1 or v > 72))
    c_np = sum(1 for v in c_vals if v is not None and v <= 0)
    checks.append(("tenure_out_of_range", t_oor))
    checks.append(("monthly_charges_not_positive", c_np))

    mismatch = 0
    for t, c, tot in zip(t_vals, c_vals, tot_vals):
        if t is not None and 1 <= t <= 72 and c is not None and c > 0 and tot is not None:
            if abs(tot - t * c) > 1e-6:
                mismatch += 1
    checks.append(("billing_total_mismatch", mismatch))

    parsed_dates = pd.to_datetime(raw_df["signup_date"], errors="coerce")
    checks.append(("unparseable_signup_date", int(parsed_dates.isna().sum())))

    unk_plan = int(((~is_miss(raw_df["plan_id"])) & (~raw_df["plan_id"].str.strip().isin(valid_plans))).sum())
    checks.append(("unknown_plan_id", unk_plan))
    return pd.DataFrame(checks, columns=["check", "value"])


def clean_subscribers(raw_df, valid_plans):
    df = raw_df.copy()
    for col in df.columns:
        df[col] = df[col].map(norm_str)

    for col in df.columns:
        if col != "cancellation_reason":
            df[col] = df[col].map(lambda x: None if x in MISSING_TOKENS else x)

    df["name"] = df["name"].map(lambda x: x.title() if x is not None else x)
    df["phone"] = df["phone"].map(lambda x: clean_phone(x) if x is not None else x)
    df["contract"] = df["contract"].map(lambda x: clean_contract(x) if x is not None else x)
    df["city"] = df["city"].map(lambda x: x.title() if x is not None else x)

    before_exact = len(df)
    df = df.drop_duplicates(keep="first")
    exact_dropped = before_exact - len(df)

    df["_orig_idx"] = range(len(df))
    df = df.sort_values(["subscriber_id", "last_updated", "_orig_idx"])
    before_key = len(df)
    df = df.drop_duplicates(subset=["subscriber_id"], keep="last")
    stale_dropped = before_key - len(df)
    df = df.drop(columns=["_orig_idx"])

    rejected = []
    keep_mask = []
    for _, row in df.iterrows():
        pid = row["plan_id"]
        if pid is None:
            rejected.append({"entity": "subscriber", "record_id": row["subscriber_id"], "reason": "missing_plan_id"})
            keep_mask.append(False)
        elif pid not in valid_plans:
            rejected.append({"entity": "subscriber", "record_id": row["subscriber_id"], "reason": "unknown_plan_id"})
            keep_mask.append(False)
        else:
            keep_mask.append(True)
    df = df[keep_mask].copy()

    t_num = df["tenure_months"].map(lambda x: None if x is None else safe_int(x))
    t_num = t_num.map(lambda x: None if (x is None or x < 1 or x > 72) else x)
    c_num = df["monthly_charges_inr"].map(lambda x: None if x is None else safe_float(x))
    c_num = c_num.map(lambda x: None if (x is None or x <= 0) else x)
    s_num = df["support_calls_30d"].map(lambda x: None if x is None else safe_int(x))
    tot_num = df["total_billed_inr"].map(lambda x: None if x is None else safe_float(x))

    df["tenure_months_imputed"] = t_num.isna()
    df["monthly_charges_inr_imputed"] = c_num.isna()
    df["support_calls_30d_imputed"] = s_num.isna()

    df["tenure_months"] = t_num
    df["monthly_charges_inr"] = c_num
    df["support_calls_30d"] = s_num

    t_med = df["tenure_months"].median()
    s_med = df["support_calls_30d"].median()
    plan_meds = df.groupby("plan_id")["monthly_charges_inr"].median().to_dict()

    df["tenure_months"] = df["tenure_months"].fillna(t_med).astype(int)
    df["support_calls_30d"] = df["support_calls_30d"].fillna(s_med).astype(int)
    df["monthly_charges_inr"] = df.apply(
        lambda r: plan_meds[r["plan_id"]] if pd.isna(r["monthly_charges_inr"]) else r["monthly_charges_inr"],
        axis=1,
    )

    dt = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = dt.isna()
    df["signup_date"] = dt.dt.strftime("%Y-%m-%d").fillna("")

    df["billing_mismatch"] = [
        (not ti) and (not ci) and (tot is not None) and (abs(tot - t * c) > 1e-6)
        for ti, ci, t, c, tot in zip(
            df["tenure_months_imputed"],
            df["monthly_charges_inr_imputed"],
            df["tenure_months"],
            df["monthly_charges_inr"],
            tot_num,
        )
    ]

    df["retention_offer_declined"] = df["retention_offer_declined"].astype(int)
    df["churned"] = df["churned"].astype(int)

    cols = [
        "subscriber_id", "name", "phone", "city", "plan_id", "contract",
        "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
        "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
        "tenure_months_imputed", "monthly_charges_inr_imputed", "support_calls_30d_imputed",
        "billing_mismatch", "signup_date_invalid",
    ]
    df = df[cols].sort_values("subscriber_id").reset_index(drop=True)
    log_counts = {
        "exact_duplicates_dropped": int(exact_dropped),
        "stale_key_duplicates_dropped": int(stale_dropped),
        "rejected_subscribers": len(rejected),
        "imputed_tenure_months": int(df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(df["signup_date_invalid"].sum()),
        "subscribers_out": len(df),
    }
    return df, rejected, log_counts


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def write_validation_report(raw_df, clean_df):
    rows = []
    for stage, df in [("raw", raw_df), ("clean", clean_df)]:
        counts = Counter()
        any_viol = 0
        for rec in df.to_dict(orient="records"):
            issues = validate_record(rec, SCHEMA)
            if issues:
                any_viol += 1
            for field, rule in issues:
                counts[(field, rule)] += 1
        for (field, rule), cnt in sorted(counts.items()):
            rows.append({"stage": stage, "field": field, "rule": rule, "violations": cnt})
        rows.append({"stage": stage, "field": "ALL", "rule": "rows_with_any_violation", "violations": any_viol})
    pd.DataFrame(rows).to_csv("outputs/validation_report.csv", index=False)


def run_imputation_experiment(clean_df):
    elig = clean_df[~clean_df["monthly_charges_inr_imputed"]].sort_values("subscriber_id").reset_index(drop=True)
    rng = random.Random(7)
    idx = rng.sample(range(len(elig)), 200)
    mask = elig.index.isin(idx)
    train = elig[~mask]
    test = elig[mask]

    g_mean = train["monthly_charges_inr"].mean()
    g_med = train["monthly_charges_inr"].median()
    p_med = train.groupby("plan_id")["monthly_charges_inr"].median().to_dict()

    out = [
        {"strategy": "global_mean", "mae_inr": round(float((test["monthly_charges_inr"] - g_mean).abs().mean()), 2)},
        {"strategy": "global_median", "mae_inr": round(float((test["monthly_charges_inr"] - g_med).abs().mean()), 2)},
        {"strategy": "plan_median", "mae_inr": round(float((test["monthly_charges_inr"] - test["plan_id"].map(p_med)).abs().mean()), 2)},
    ]
    pd.DataFrame(out).to_csv("outputs/imputation_experiment.csv", index=False)


def main():
    os.makedirs("data/clean", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    plans = pd.read_csv("data/plans.csv", dtype=str)
    valid_plans = set(plans["plan_id"].str.strip())
    raw_df = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)

    audit_raw(raw_df, valid_plans).to_csv("outputs/audit_report.csv", index=False)

    clean_df1, rej_subs, log_counts = clean_subscribers(raw_df, valid_plans)
    clean_df1.to_csv("data/clean/subscribers.csv", index=False)
    h1 = sha256_file("data/clean/subscribers.csv")

    clean_df2, _, _ = clean_subscribers(raw_df, valid_plans)
    clean_df2.to_csv("data/clean/subscribers.csv", index=False)
    h2 = sha256_file("data/clean/subscribers.csv")

    write_validation_report(raw_df, clean_df1.astype(str))
    run_imputation_experiment(clean_df1)

    valid_subs = set(clean_df1["subscriber_id"])

    api = MockTicketAPI()
    tickets_raw, _ = fetch_all(api, per_page=50, sleep=lambda s: None)
    tickets_clean = []
    rej_tickets = []
    for t in tickets_raw:
        if t["subscriber_id"] not in valid_subs:
            rej_tickets.append({"entity": "ticket", "record_id": t["ticket_id"], "reason": "orphan_subscriber"})
        else:
            tc = dict(t)
            tc["created_at"] = pd.to_datetime(tc["created_at"]).strftime("%Y-%m-%dT%H:%M:%S")
            tc["resolution_hours"] = "" if tc["resolution_hours"] is None else tc["resolution_hours"]
            tickets_clean.append(tc)
    tickets_clean.sort(key=lambda x: x["ticket_id"])
    t_cols = ["ticket_id", "subscriber_id", "created_at", "category", "channel", "priority", "city", "agent_id", "resolution_hours", "text"]
    pd.DataFrame(tickets_clean)[t_cols].to_csv("data/clean/tickets.csv", index=False)

    usage = pd.read_csv("data/monthly_usage.csv", dtype=str)
    usage_keep = []
    rej_usage = []
    for _, r in usage.iterrows():
        if r["subscriber_id"] not in valid_subs:
            rej_usage.append({"entity": "monthly_usage", "record_id": f"{r['subscriber_id']}|{r['month']}", "reason": "orphan_subscriber"})
        else:
            usage_keep.append(r.to_dict())
    pd.DataFrame(usage_keep).to_csv("data/clean/monthly_usage.csv", index=False)

    pd.DataFrame(rej_subs + rej_tickets + rej_usage).to_csv("outputs/rejected_rows.csv", index=False)

    log_counts.update({
        "tickets_out": len(tickets_clean),
        "usage_rows_out": len(usage_keep),
        "rejected_tickets": len(rej_tickets),
        "rejected_usage_rows": len(rej_usage),
        "sha256_run1": h1,
        "sha256_run2": h2,
    })
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(log_counts, f, indent=2)
    print(json.dumps(log_counts, indent=2))


if __name__ == "__main__":
    main()
