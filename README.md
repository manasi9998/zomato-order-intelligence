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

(Rows for Part E are added as they are built.)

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
