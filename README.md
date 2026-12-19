# Zomato Order Intelligence Platform (capstone)

One repository for the whole system: data audit (Part A), ETA / cancellation / neural models (Part B),
segmentation, anomalies and recommender (Part C), support assistant (Part D), serving and responsible AI (Part E).
All data is synthetic and produced by `data/generate_data.py` (seed 2026). No real Zomato data is used.

Environment used: Python 3.13, packages pinned in `requirements.txt`. Part D free path: local `Qwen/Qwen2.5-0.5B-Instruct` (CPU), embeddings `sentence-transformers/all-MiniLM-L6-v2`, cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`, in-process ChromaDB; no stub was needed. Run `scripts/partD_build_index.py` before the other Part D scripts (the Chroma folder is gitignored). All scripts fix seed 42 and run from the repo root.

## Reproduce (run from the repository root, in order)

| # | Command | One-line result |
|---|---|---|
| 0 | `python data/generate_data.py` | 12,400 raw order rows (400 duplicates), cancel rate 0.0653, 19,694 interactions |
| A | `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | cleaned rows 11,960; train 9,568 / test 2,392; all assertions pass; writes `reports/partA_data_audit.md` |
| B1 | `PYTHONPATH=. python scripts/partB_eta.py` (about 7 min) | Lasso chosen by CV; test RMSE 5.57 vs baseline 14.75 (62% lower); writes ETA report, experiment log and `models/eta_pipeline.joblib` |
| B2 | `PYTHONPATH=. python scripts/partB_cancel.py` | XGBoost chosen by CV PR-AUC (near-tie reported); cost-optimal threshold 0.63; writes cancellation report, `models/cancel_pipeline.joblib`, `models/cancel_threshold.json` |
| B3 | `PYTHONPATH=. python scripts/partB_neural.py` | MLP (4,609 params) early-stops at epoch 19; test cost INR 5,750 vs XGBoost 5,230 per 1,000 orders, so XGBoost is recommended; writes `models/cancel_mlp.pt` |
| C | `PYTHONPATH=. python scripts/partC_intelligence.py` | K=3 segments; z-score flags all 120 injected baskets (F1 1.00); item-based CF RMSE 1.006 vs global mean 1.175; writes `reports/partC_customer_intelligence.md` |
| D1 | `PYTHONPATH=. python scripts/partD_triage.py` (about 7 min on CPU) | zero-shot vs few-shot triage on 100 tickets (87% vs 83%, 0 invalid) |
| D2 | `PYTHONPATH=. python scripts/partD_build_index.py` | Chroma cosine collection with 18 documents, dimension 384, unit-length vectors |
| D3 | `PYTHONPATH=. python scripts/partD_retrieval.py` | Hit Rate@3 / MRR for dense, BM25, hybrid, hybrid + cross-encoder; best retriever saved to `models/rag_config.json` |
| D4 | `PYTHONPATH=. python scripts/partD_rag.py` | similarity-threshold sweep; chosen threshold 0.25 saved to `models/rag_config.json` |
| D5 | `PYTHONPATH=. python scripts/partD_guardrails.py` | input guard table (20 prompts), harmful-content policy, output guard |
| D6 | `PYTHONPATH=. python scripts/partD_evaluate.py` (about 9 min) | judge scores, component-wise failure table; human grades go in `data/human_grades.json` |
| E1 | `PYTHONPATH=. python tests/api_checks.py` | 5 API checks pass (200s, 422, API == offline within 1e-9, injection refused) |
| E2 | `PYTHONPATH=. python mlops/pipeline_gates.py` | three release gates PASS (exit 0); add `--train <file>` to test a failing file (exit 1) |
| E3 | `PYTHONPATH=. python scripts/partE_drift.py` | PSI/KS tables: no drift on test, significant drift for distance_km (PSI 4.9) and weather on the shifted copy |
| E4 | `PYTHONPATH=. python scripts/partE_monitoring_demo.py` | 200 requests: P50 / P95 / P99 latency and 20 JSON log lines |
| E5 | `PYTHONPATH=. python scripts/partE_responsible_ai.py` | fairness by city, privacy table, oversight bands, model cards, decision records |
| E6 | `PYTHONPATH=. python scripts/partE_run_verification.py` (a few minutes) | runs E1, E2 (pass and fail), E4 and writes `docs/verification_log.md` |

Reports are in `reports/` (one per Part / Stage), model cards and decision records in `docs/`.

## Run the API (for a new engineer)

```
python -m venv .venv && .venv/Scripts/activate        # on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt                       # CPU torch: see the comment at the top of requirements.txt
python data/generate_data.py                          # only if data/ is missing
PYTHONPATH=. python scripts/partD_build_index.py      # rebuilds the gitignored Chroma store (needed by /support/ask)
PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Then open `/docs` for the interactive endpoints, or call `GET /health`, `POST /predict/eta`, `POST /predict/cancel-risk`, `POST /support/ask`.
Docker: `docker build -t zomato-oi .` then `docker run -p 8000:8000 zomato-oi` (Docker was not installed on the development machine, so the image was never built; see `docs/verification_log.md`).

## Free-path choices

- Language model: local `Qwen/Qwen2.5-0.5B-Instruct` on CPU (no stub needed); embeddings `sentence-transformers/all-MiniLM-L6-v2`; cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`; in-process ChromaDB; BM25 from `rank-bm25`.
- Stack: Python 3.13, NumPy 2.5, pandas 3.1, scikit-learn 1.10, XGBoost 3.4, PyTorch 2.15 (CPU), FastAPI 0.168; exact pins in `requirements.txt`.
- Docker: Dockerfile written but not built (not installed on the development machine).

## Data dictionary - `orders.csv` (raw, deliberately dirty)

| Column | Meaning |
|---|---|
| order_id | identifier |
| customer_id | joins to customers.csv |
| restaurant_id | joins to restaurants.csv |
| order_ts | order time as text, two formats (YYYY-MM-DD HH:MM and DD/MM/YYYY HH:MM) |
| city | inconsistent case, stray spaces, spelling "Bangalore" |
| items | number of items |
| order_value_inr | basket value in INR, some rows stored as text such as `INR 1,240` |
| distance_km | restaurant-to-customer distance |
| prep_time_min | kitchen preparation time |
| rider_load | orders already assigned to the rider |
| weather | clear, rain, heavy_rain, or the text `NA` |
| payment_mode | upi, card, cod, wallet |
| promo_used | 0/1 |
| delivery_time_min | target of Part B Stage 1 (ETA) |
| cancelled | 0/1, target of Part B Stage 2 (cancellation risk) |
| refund_issued | 0/1, recorded after the order outcome (leaky) |

## Other data files

- `restaurants.csv`: restaurant_id, cuisine, rating, avg_prep_min, price_tier (1 to 3).
- `customers.csv`: customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share (three hidden behavioural segments, used in Part C).
- `interactions.csv`: user_id, restaurant_id, rating (1 to 5); a separate rating panel, user_id is not customers.csv's customer_id.
- `tickets.csv`: ticket_id, text, category (delivery_delay, refund, wrong_item, payment_failure, food_quality, account).
- `help_center.json`, `golden_set.json`: 18 policy documents (doc_id, text) and 16 questions with the expected_doc_id that answers each.
- `anomaly_truth.csv`: order_id of the 120 injected abnormal baskets; used only to score detectors in Part C.
- Part A outputs: `train.csv`, `test.csv` (missing values kept), `train_imputed.csv`, `test_imputed.csv` (train-learned imputation).

## Fresh-clone reproduction check

On 20 December 2026 the committed state of `main` (commit `ee5e853`) was cloned into an empty folder, a new virtual environment was created, `requirements.txt` was installed, and every command in the table above (0 to E6) was run in order from the repository root. Every step exited with status 0.

| step | seconds | | step | seconds |
|---|---|---|---|---|
| pip install | 439 | | D2 build index | 35 |
| 0 generate data | 2 | | D3 retrieval | 40 |
| A clean and audit | 6 | | D4 threshold sweep | 44 |
| B1 ETA | 329 | | D5 guardrails | 52 |
| B2 cancellation | 20 | | D6 judge evaluation | 377 |
| B3 neural | 12 | | E1 API checks | 43 |
| C intelligence | 5 | | E2 gates | 8 |
| D1 triage | 391 | | E3 drift / E4 monitoring / E5 responsible AI / E6 verification | 7 / 13 / 8 / 74 |

What matched and what did not:
- The three saved models (`eta_pipeline.joblib`, `cancel_pipeline.joblib`, `cancel_mlp.pt`) and `cancel_threshold.json` were reproduced byte for byte, and every report was identical except for the items below.
- Expected run-to-run differences: timestamps, the run date and latency figures in `docs/verification_log.md` and in the latency row of the Part E report; last-digit floating-point noise in a few random-forest rows of `experiments/experiment_log.csv`.
- Not covered by this check: a first-time download of the Hugging Face models (they were already cached on the test machine), other operating systems or Python versions, and the Docker image build (Docker was not available).
