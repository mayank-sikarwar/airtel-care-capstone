import json
import os
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# Cost assumptions in INR
COST_FN = 4000   # missed churner
COST_FP = 400    # unnecessary retention offer

def main():
    os.makedirs("outputs", exist_ok=True)
    df = pd.read_csv("outputs/subscriber_features.csv")

    # Fill ticket counts that are NULL (no tickets) with 0
    df["tickets_90d"] = df["tickets_90d"].fillna(0)
    df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)

    # Encode categorical features (12 features total, no leakage columns)
    df_enc = df.copy()
    df_enc["line_mobile"] = (df_enc["line"] == "mobile").astype(int)
    df_enc["contract_one_year"] = (df_enc["contract"] == "one-year").astype(int)
    df_enc["contract_two_year"] = (df_enc["contract"] == "two-year").astype(int)

    feature_cols = [
        "line_mobile",
        "contract_one_year",
        "contract_two_year",
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "autopay",
        "tickets_90d",
        "avg_resolution_hours",
        "high_priority_tickets",
        "usage_change_pct",
        "usage_3m_avg_gb",
    ]

    X = df_enc[feature_cols].copy()
    y = df_enc["churned"].astype(int).to_numpy()

    # Fill missing avg_resolution_hours with median (computed only after split for strictness, or 0/median)
    X_train_raw, X_test_raw, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, df.index, test_size=0.2, stratify=y, random_state=42
    )
    med_res = X_train_raw["avg_resolution_hours"].median()
    X_train = X_train_raw.fillna({"avg_resolution_hours": med_res})
    X_test = X_test_raw.fillna({"avg_resolution_hours": med_res})
    X_full = X.fillna({"avg_resolution_hours": med_res})

    # 1. Split and baseline
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    dummy_pred = dummy.predict(X_test)
    split_baseline = {
        "n_total": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "train_churn_rate": round(float(y_train.mean()), 4),
        "test_churn_rate": round(float(y_test.mean()), 4),
        "dummy_accuracy": round(float((dummy_pred == y_test).mean()), 4),
        "dummy_f1": round(float(f1_score(y_test, dummy_pred, zero_division=0)), 4),
        "dummy_recall": round(float(recall_score(y_test, dummy_pred, zero_division=0)), 4),
        "n_features": len(feature_cols),
    }
    with open("outputs/split_and_baseline.json", "w", encoding="utf-8") as f:
        json.dump(split_baseline, f, indent=2)

    # 2. Leakage scan
    leak_rows = [
        {"column": "cancellation_reason", "is_leakage": True, "reason": "Populated only when churned=1"},
        {"column": "retention_offer_declined", "is_leakage": True, "reason": "Recorded during cancellation process (85% churned vs 3% loyal)"},
    ]
    pd.DataFrame(leak_rows).to_csv("outputs/leakage_scan.csv", index=False)

    # 3. Leakage model comparison
    X_leak = X_full.copy()
    X_leak["retention_offer_declined"] = df["retention_offer_declined"].astype(int)
    Xl_tr, Xl_te, yl_tr, yl_te = train_test_split(X_leak, y, test_size=0.2, stratify=y, random_state=42)
    lr_leak = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(random_state=42, max_iter=1000))])
    lr_leak.fit(Xl_tr, yl_tr)
    p_leak = lr_leak.predict_proba(Xl_te)[:, 1]

    lr_clean = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(random_state=42, max_iter=1000))])
    lr_clean.fit(X_train, y_train)
    p_clean = lr_clean.predict_proba(X_test)[:, 1]

    pd.DataFrame([
        {"model": "with_leakage", "roc_auc": round(float(roc_auc_score(yl_te, p_leak)), 4), "pr_auc": round(float(average_precision_score(yl_te, p_leak)), 4)},
        {"model": "clean_features", "roc_auc": round(float(roc_auc_score(y_test, p_clean)), 4), "pr_auc": round(float(average_precision_score(y_test, p_clean)), 4)},
    ]).to_csv("outputs/leakage_model_comparison.csv", index=False)

    # 4. Model comparison (5-fold Stratified CV on train)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        "logistic_regression": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(random_state=42, max_iter=1000))]),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "gradient_boosting": GradientBoostingClassifier(random_state=42),
    }
    comp_rows = []
    for name, pipe in models.items():
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=["roc_auc", "average_precision", "f1"])
        comp_rows.append({
            "model": name,
            "cv_roc_auc": round(float(res["test_roc_auc"].mean()), 4),
            "cv_pr_auc": round(float(res["test_average_precision"].mean()), 4),
            "cv_f1": round(float(res["test_f1"].mean()), 4),
        })
    pd.DataFrame(comp_rows).to_csv("outputs/model_comparison.csv", index=False)

    # 5. Imbalance comparison (Logistic Regression on train via CV)
    imb_models = {
        "none": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(random_state=42, max_iter=1000))]),
        "class_weight_balanced": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000))]),
        "smote": ImbPipeline([("scaler", StandardScaler()), ("smote", SMOTE(random_state=42)), ("clf", LogisticRegression(random_state=42, max_iter=1000))]),
    }
    imb_rows = []
    for name, pipe in imb_models.items():
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=["roc_auc", "average_precision", "f1", "recall"])
        imb_rows.append({
            "strategy": name,
            "cv_roc_auc": round(float(res["test_roc_auc"].mean()), 4),
            "cv_pr_auc": round(float(res["test_average_precision"].mean()), 4),
            "cv_f1": round(float(res["test_f1"].mean()), 4),
            "cv_recall": round(float(res["test_recall"].mean()), 4),
        })
    pd.DataFrame(imb_rows).to_csv("outputs/imbalance_comparison.csv", index=False)

    # 6. Threshold table on test set using clean Logistic Regression
    thresholds = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    t_rows = []
    for t in thresholds:
        preds = (p_clean >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
        cost = int(fn * COST_FN + fp * COST_FP)
        t_rows.append({
            "threshold": t,
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "total_cost_inr": cost,
        })
    t_df = pd.DataFrame(t_rows)
    t_df.to_csv("outputs/threshold_table.csv", index=False)

    best_row = t_df.loc[t_df["total_cost_inr"].idxmin()]
    chosen = {
        "model": "logistic_regression",
        "threshold": float(best_row["threshold"]),
        "total_cost_inr": int(best_row["total_cost_inr"]),
        "precision": float(best_row["precision"]),
        "recall": float(best_row["recall"]),
        "f1": float(best_row["f1"]),
        "cost_fn_inr": COST_FN,
        "cost_fp_inr": COST_FP,
    }
    with open("outputs/chosen_threshold.json", "w", encoding="utf-8") as f:
        json.dump(chosen, f, indent=2)

    # 7. LR coefficients
    coef_vals = lr_clean.named_steps["clf"].coef_[0]
    coef_df = pd.DataFrame({
        "feature": feature_cols,
        "coefficient": np.round(coef_vals, 4),
        "abs_coefficient": np.round(np.abs(coef_vals), 4),
    }).sort_values("abs_coefficient", ascending=False)
    coef_df.to_csv("outputs/lr_coefficients.csv", index=False)

    # 8. Score all subscribers and assign risk bands
    all_probs = lr_clean.predict_proba(X_full)[:, 1]
    def band(p):
        if p >= 0.30:
            return "High"
        if p >= 0.15:
            return "Medium"
        return "Low"

    scores = pd.DataFrame({
        "subscriber_id": df["subscriber_id"],
        "churn_probability": np.round(all_probs, 4),
        "risk_band": [band(p) for p in all_probs],
        "churned": y,
    })
    scores.to_csv("outputs/churn_scores.csv", index=False)

    summary = {
        "n_subscribers": int(len(scores)),
        "high_count": int((scores["risk_band"] == "High").sum()),
        "medium_count": int((scores["risk_band"] == "Medium").sum()),
        "low_count": int((scores["risk_band"] == "Low").sum()),
        "high_churn_rate": round(float(scores[scores["risk_band"] == "High"]["churned"].mean()), 4),
        "medium_churn_rate": round(float(scores[scores["risk_band"] == "Medium"]["churned"].mean()), 4),
        "low_churn_rate": round(float(scores[scores["risk_band"] == "Low"]["churned"].mean()), 4),
    }
    with open("outputs/churn_scores_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Part D complete!")
    print("Chosen threshold:", chosen)
    print("Risk band summary:", summary)


if __name__ == "__main__":
    main()
