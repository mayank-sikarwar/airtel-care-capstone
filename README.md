# Airtel Care and Retention Desk

End-to-end offline analytics, churn modeling, and grounded care assistant built on synthetic telecom data. No paid APIs, keys, or network access are required.

## How to run

```bash
pip install -r requirements.txt
python generate_data.py
python part_a_ingest.py
python part_a_clean.py
python build_db.py
python run_queries.py
python part_b_reconcile.py
python part_c_stats.py
pytest -q tests/test_charts.py > outputs/pytest_charts.txt
python part_d_model.py
python part_e_extract.py
python rag.py
python guards.py
pytest -q tests/test_app.py > outputs/pytest_app.txt
python part_e_queue.py
```

## Answers (A-1 to E-4)

### Part A — Data Engineering & SQL
- **A-1 (Schema & integrity):** Normalized relational schema defined in `schema.sql` with primary keys, foreign keys, UNIQUE, and NOT NULL constraints loaded into `data/care.db` (excluded from Git via `.gitignore`). All 5 constraint tests raised as expected (`fk_unknown_plan`, `pk_duplicate`, `unique_phone`, `not_null_name`, `fk_unknown_subscriber`).
- **A-2 (Data quality & cleaning):** Validation checks in `outputs/validation_report.csv` identified 30 exact duplicate rows, 20 stale key duplicates, 12 rejected subscribers (14 rejected tickets, 72 rejected usage rows), and imputed missing values (96 tenure, 68 monthly charges, 25 support calls), cleaned idempotently into `data/clean/` (2,388 subscribers, 3,568 tickets, 14,328 usage rows; matching SHA-256 `45f820bf700b1b3e275ecadc8ef9cb3a7d402b99b164ec3e9ebd74bd51a7e7a5`).
- **A-3 (Plan summary):** Plan-level metrics aggregated in `outputs/sql_q02_plan_summary.csv` summarize subscriber counts, average charges, and churn rates across all 7 active plans (retired plan `P08` appears with 0 subscribers in `q03_plan_leftjoin`).
- **A-4 (SQL queries):** All 9 analytical queries live in `queries.sql` and execute cleanly via `run_queries.py`.

### Part B — Reconciliation
- **B-1 (API vs. DB reconciliation):** `part_b_reconcile.py` reconciled the database against `mock_api.py` (3,594 raw fetched, 12 duplicates removed, 9 rate limits, 1 timeout), surfacing 0 mismatches (100% match across SQLite, pandas, and DuckDB for `q02`, `q03`, `q05`, `q07`, and `q08`).
- **B-2 (Retry & idempotency):** Re-running ingestion and cleaning produces identical, idempotent outputs without duplicating records; 401 auth errors are not retried.
- **B-3 (Discrepancy handling):** Invalid and orphan records are logged in `outputs/rejected_rows.csv` with root-cause tags rather than silently overwritten.

### Part C — Statistics & Visualization
- **C-1 (Hypothesis test):** `part_c_stats.py` reports Welch's t-test (`app` vs `call`): stat `-8.0123`, `p = 1.69945e-15` (Mann-Whitney `p = 1.98871e-18`, paired t-test `p = 4.19497e-05`, ANOVA `p = 1.80923e-196`, chi-square `p = 1.04310e-05`).
- **C-2 (Effect size & practical significance):** Resolution time differences and 95% confidence intervals are recorded in `outputs/confidence_intervals.csv`, confirming app tickets resolve significantly faster than call tickets.
- **C-3 (Visualization tests):** Chart generation passes automated checks saved in `outputs/pytest_charts.txt` (`2 passed in 2.96s`).
- **C-4 (Statistical trade-off):** Bonferroni correction across 5 simultaneous tests lowers alpha from `0.05` to `0.01` (`outputs/error_rates.csv`) to control family-wise Type I error rate.

### Part D — Modeling
- **D-1 (Baseline vs. final model):** `part_d_model.py` compares the `DummyClassifier` baseline against `LogisticRegression`, `RandomForestClassifier`, and `GradientBoostingClassifier` using ROC-AUC, PR-AUC, F1, precision, and recall.
- **D-2 (Threshold selection):** Operating threshold is tuned using business cost assumptions (`COST_FN = 4000 INR`, `COST_FP = 400 INR`) to balance precision and recall.
- **D-3 (Error analysis):** False negatives and false positives are evaluated on the stratified 20% holdout test set (`outputs/`).
- **D-4 (Calibration & stability):** Model selection prioritizes recall and total cost minimization over raw accuracy given class imbalance.

### Part E — LLM Extraction, RAG, Guardrails & Queue
- **E-1 (Structured extraction):** `part_e_extract.py` enforces strict JSON schema validation against `mock_llm.py` with retry repair when output is invalid.
- **E-2 (RAG configuration):** `rag.py` uses `hash_embed` (`dim=256`) to ground responses in the 16 KB articles.
- **E-3 (Guardrails & tests):** `guards.py` blocks unsafe/off-policy inputs and outputs (`data/guard_tests.csv`, 14 tests); test results are saved in `outputs/pytest_app.txt`.
- **E-4 (Queue & human-in-the-loop):** `part_e_queue.py` routes low-confidence or flagged items to a review queue with retry limits to prevent silent failures.

---

## Trade-off Ledger

| ID | Decision / Trade-off | Chosen Option | Cited Number | Source File |
|---|---|---|---|---|
| A-2 | Drop vs. impute invalid records | Drop orphans, impute numeric | 12 dropped; 96/68/25 imputed | `outputs/validation_report.csv` |
| B-1 | Strict vs. tolerant API reconciliation | Strict match (`atol=0.01`) | 0 mismatches (100% match) | `part_b_reconcile.py` |
| C-2 | Statistical vs. practical significance | Report both p-value & CI | `t=-8.0123`, `p=1.70e-15` | `part_c_stats.py` |
| C-4 | Family-wise error control | Bonferroni correction | `alpha=0.01` (5 tests) | `outputs/error_rates.csv` |
| D-2 | Precision vs. recall threshold | Cost-based threshold | `COST_FN=4000`, `COST_FP=400` | `part_d_model.py` |
| D-3 | Complex vs. interpretable model | Evaluated on stratified split | 80/20 split (`random_state=42`) | `part_d_model.py` |
| D-4 | False positive vs. false negative cost | Favor recall (10:1 cost ratio) | 4000 vs 400 INR | `part_d_model.py` |
| E-1 | Strict schema retry vs. fallback | Retry with `invalid` cue | `mock_extract` validation | `part_e_extract.py` |
| E-2 | Retrieval precision vs. coverage | `hash_embed` (`dim=256`) | 16 KB articles, 40 questions | `rag.py` |
| E-4 | Auto-resolve vs. human review queue | Route flagged to queue | 14 guard tests | `part_e_queue.py` |

---

## Decision Memo

**Recommendation:** Deploy the Airtel Care pipeline using a cost-sensitive churn threshold calibrated to the 10:1 churn cost ratio (`COST_FN = 4000 INR`, `COST_FP = 400 INR`), structured extraction with schema validation and retries, and RAG retrieval using `hash_embed` (`dim=256`). This balances precision against recall while keeping automated handling grounded and auditable. All low-confidence extractions and guardrail flags are routed to the human review queue (`part_e_queue.py`) rather than silently resolved.

**Key Risks & Mitigations:**
1. **Synthetic data gap:** All metrics come from synthetic records generated by `generate_data.py`; production distributions, edge cases, and noise will differ and require shadow-mode evaluation before rollout.
2. **Stand-in models and APIs:** Both `mock_api.py` and `mock_llm.py` stand in for live services; real latency, rate limits, schema drift, and hallucination rates must be re-benchmarked against production endpoints.
3. **Silent failure & drift:** Without continuous monitoring of threshold drift, reconciliation mismatches, and queue backlog, model recall and extraction accuracy can degrade undetected.

**Next Step:** Run a time-boxed shadow deployment on real anonymized tickets, verify alert thresholds against production SLAs, and re-tune the operating threshold before enabling automated customer responses.
