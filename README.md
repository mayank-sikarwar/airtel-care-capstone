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
