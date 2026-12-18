import json
import os
import numpy as np
import pandas as pd
from scipy import stats


def main():
    os.makedirs("outputs", exist_ok=True)
    tickets = pd.read_csv("data/clean/tickets.csv")
    closed = tickets[tickets["resolution_hours"].notna()].copy()
    closed["resolution_hours"] = closed["resolution_hours"].astype(float)
    agents = pd.read_csv("data/agents.csv")

    # 1. Descriptives
    desc_rows = []
    for name, grp in [("ALL", closed)] + list(closed.groupby("category")):
        vals = grp["resolution_hours"].to_numpy()
        desc_rows.append({
            "group": name,
            "n": len(vals),
            "mean": round(float(np.mean(vals)), 4),
            "median": round(float(np.median(vals)), 4),
            "std": round(float(np.std(vals, ddof=1)), 4),
            "iqr": round(float(np.percentile(vals, 75) - np.percentile(vals, 25)), 4),
            "skew": round(float(stats.skew(vals)), 4),
        })
    pd.DataFrame(desc_rows).to_csv("outputs/descriptives.csv", index=False)

    # 2. Outliers on closed resolution_hours
    v = closed["resolution_hours"].to_numpy()
    q1, q3 = np.percentile(v, [25, 75])
    iqr = q3 - q1
    iqr_low, iqr_high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_iqr = int(((v < iqr_low) | (v > iqr_high)).sum())

    z = np.abs(stats.zscore(v, ddof=1))
    n_z = int((z > 3).sum())

    med = np.median(v)
    mad = np.median(np.abs(v - med))
    mod_z = 0.6745 * np.abs(v - med) / mad if mad > 0 else np.zeros_like(v)
    n_modz = int((mod_z > 3.5).sum())

    outliers = [
        {"method": "iqr_1.5", "n_outliers": n_iqr, "share_pct": round(100.0 * n_iqr / len(v), 2)},
        {"method": "zscore_3", "n_outliers": n_z, "share_pct": round(100.0 * n_z / len(v), 2)},
        {"method": "modified_z_3.5", "n_outliers": n_modz, "share_pct": round(100.0 * n_modz / len(v), 2)},
    ]
    pd.DataFrame(outliers).to_csv("outputs/outliers.csv", index=False)

    # 3. Sampling (simple random vs stratified by city)
    rng = np.random.default_rng(42)
    pop_mean = float(v.mean())
    srs_idx = rng.choice(len(closed), size=200, replace=False)
    srs_mean = float(closed.iloc[srs_idx]["resolution_hours"].mean())

    strat_samples = []
    for city, grp in closed.groupby("city"):
        k = max(1, int(round(200 * len(grp) / len(closed))))
        idx = rng.choice(len(grp), size=min(k, len(grp)), replace=False)
        strat_samples.append(grp.iloc[idx])
    strat_df = pd.concat(strat_samples)
    strat_mean = float(strat_df["resolution_hours"].mean())

    sampling = [
        {"method": "population", "n": len(closed), "mean_hours": round(pop_mean, 4)},
        {"method": "simple_random", "n": len(srs_idx), "mean_hours": round(srs_mean, 4)},
        {"method": "stratified_city", "n": len(strat_df), "mean_hours": round(strat_mean, 4)},
    ]
    pd.DataFrame(sampling).to_csv("outputs/sampling.csv", index=False)

    # 4. Central Limit Theorem (1000 sample means of size n=40)
    clt_means = [float(rng.choice(v, size=40, replace=True).mean()) for _ in range(1000)]
    clt = {
        "n_samples": 1000,
        "sample_size": 40,
        "pop_mean": round(pop_mean, 4),
        "pop_std": round(float(np.std(v, ddof=1)), 4),
        "mean_of_means": round(float(np.mean(clt_means)), 4),
        "std_of_means": round(float(np.std(clt_means, ddof=1)), 4),
        "theoretical_se": round(float(np.std(v, ddof=1) / np.sqrt(40)), 4),
        "skew_of_means": round(float(stats.skew(clt_means)), 4),
    }
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt, f, indent=2)

    # 5. Hypothesis tests
    ht_rows = []

    # Welch t-test: app vs call resolution_hours
    app_h = closed[closed["channel"] == "app"]["resolution_hours"].to_numpy()
    call_h = closed[closed["channel"] == "call"]["resolution_hours"].to_numpy()
    t_stat, p_val = stats.ttest_ind(app_h, call_h, equal_var=False)
    ht_rows.append({"test": "welch_t_app_vs_call", "stat": round(float(t_stat), 4), "p_value": float(f"{p_val:.6g}"), "reject_005": bool(p_val < 0.05)})

    # Mann-Whitney U: app vs call
    u_stat, p_mw = stats.mannwhitneyu(app_h, call_h, alternative="two-sided")
    ht_rows.append({"test": "mann_whitney_app_vs_call", "stat": round(float(u_stat), 4), "p_value": float(f"{p_mw:.6g}"), "reject_005": bool(p_mw < 0.05)})

    # Paired t-test: agents hours_before vs hours_after
    pt_stat, p_pt = stats.ttest_rel(agents["hours_before"], agents["hours_after"])
    ht_rows.append({"test": "paired_t_agents_before_after", "stat": round(float(pt_stat), 4), "p_value": float(f"{p_pt:.6g}"), "reject_005": bool(p_pt < 0.05)})

    # One-way ANOVA across categories
    cat_groups = [g["resolution_hours"].to_numpy() for _, g in closed.groupby("category")]
    f_stat, p_anova = stats.f_oneway(*cat_groups)
    ht_rows.append({"test": "anova_categories", "stat": round(float(f_stat), 4), "p_value": float(f"{p_anova:.6g}"), "reject_005": bool(p_anova < 0.05)})

    # Chi-square: city vs channel
    ct = pd.crosstab(tickets["city"], tickets["channel"])
    chi2, p_chi, dof, _ = stats.chi2_contingency(ct)
    ht_rows.append({"test": "chi2_city_vs_channel", "stat": round(float(chi2), 4), "p_value": float(f"{p_chi:.6g}"), "reject_005": bool(p_chi < 0.05)})

    pd.DataFrame(ht_rows).to_csv("outputs/hypothesis_tests.csv", index=False)

    # 6. Confidence intervals (95%)
    ci_rows = []
    # Mean resolution_hours (t-interval)
    se = np.std(v, ddof=1) / np.sqrt(len(v))
    t_crit = stats.t.ppf(0.975, df=len(v) - 1)
    ci_rows.append({"metric": "mean_resolution_hours", "estimate": round(pop_mean, 4), "ci_low": round(pop_mean - t_crit * se, 4), "ci_high": round(pop_mean + t_crit * se, 4)})

    # Bootstrap CI for median resolution_hours
    boot_meds = [float(np.median(rng.choice(v, size=len(v), replace=True))) for _ in range(1000)]
    ci_rows.append({
        "metric": "median_resolution_hours_boot",
        "estimate": round(float(np.median(v)), 4),
        "ci_low": round(float(np.percentile(boot_meds, 2.5)), 4),
        "ci_high": round(float(np.percentile(boot_meds, 97.5)), 4),
    })

    # Difference app - call
    diff = app_h.mean() - call_h.mean()
    se_diff = np.sqrt(np.var(app_h, ddof=1) / len(app_h) + np.var(call_h, ddof=1) / len(call_h))
    ci_rows.append({
        "metric": "diff_app_minus_call",
        "estimate": round(float(diff), 4),
        "ci_low": round(float(diff - 1.96 * se_diff), 4),
        "ci_high": round(float(diff + 1.96 * se_diff), 4),
    })
    pd.DataFrame(ci_rows).to_csv("outputs/confidence_intervals.csv", index=False)

    # 7. Type I / II / power summary (Bonferroni for 5 tests)
    err_rows = [
        {"alpha": 0.05, "n_tests": 5, "bonferroni_alpha": round(0.05 / 5, 4), "fwer_uncorrected": round(1 - (1 - 0.05) ** 5, 4)},
    ]
    pd.DataFrame(err_rows).to_csv("outputs/error_rates.csv", index=False)
    print("Part C stats written successfully!")
    print(pd.DataFrame(ht_rows).to_string(index=False))


if __name__ == "__main__":
    main()
