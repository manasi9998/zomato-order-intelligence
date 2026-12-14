"""Part E structured logging and metrics: send 200 simulated requests through the test client and report latency percentiles.

Run from the repo root:  PYTHONPATH=. python scripts/partE_monitoring_demo.py
Updates the 'monitoring' block of reports/partE_serving_and_responsible_ai.md.
"""
import json
import random

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import LOG_PATH, app
from mlops.monitoring import METRICS
from src.reporting import md_table, update_section

random.seed(42)
np.random.seed(42)
FIELDS = ["restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km", "rider_load", "weather", "payment_mode", "promo_used"]
test = pd.read_csv("data/test.csv").dropna(subset=FIELDS)
rows = test.sample(200, random_state=42)
if LOG_PATH.exists():
    LOG_PATH.unlink()
METRICS.reset()
with TestClient(app) as client:
    for i, (_, row) in enumerate(rows.iterrows()):
        body = {k: (row[k].item() if hasattr(row[k], "item") else row[k]) for k in FIELDS}
        body["rider_load"] = int(body["rider_load"])
        ep = "/predict/eta" if i % 2 == 0 else "/predict/cancel-risk"
        assert client.post(ep, json=body).status_code == 200
    snap = client.get("/metrics").json()
lat = snap["latency_ms"]
print("200 simulated requests sent (100 ETA, 100 cancel-risk)")
print(json.dumps(snap, indent=2))
lines = LOG_PATH.read_text(encoding="utf-8").splitlines()
sample = lines[:20]
print(f"\nFirst 20 of {len(lines)} lines in logs/predictions.jsonl:")
print("\n".join(sample))
forbidden = ["restaurant_id", "order_value", "distance", "city", "payment", "weather", "question"]
assert not any(f in "".join(lines) for f in forbidden), "a request field leaked into the logs"
assert all(set(json.loads(l)) == {"timestamp", "model_version", "endpoint", "prediction", "confidence", "latency_ms"} for l in lines)

body = f"""## 4. Structured logging and metrics (2 marks)

Every prediction request writes one JSON line to `logs/predictions.jsonl` (gitignored; sample lines are in `docs/verification_log.md`) with exactly these keys: `timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, `latency_ms`. Never the request body, personal data or any key (asserted: no request field name appears in any of the {len(lines)} lines). The ETA "confidence" is a nominal figure, 1 - (cross-validated RMSE 5.4 min / predicted ETA); for cancel-risk it is max(p, 1 - p); for the support assistant it is the top retrieval similarity.

`mlops/monitoring.py` keeps three metric types: a **counter** (total predictions, total errors; validation failures and exceptions count as errors), a **gauge** (share of the last 100 cancel-risk predictions that were flagged, now {snap['flagged_share_last_100_cancel_predictions']:.2f}) and a **latency distribution**. They are served at `GET /metrics`.

200 simulated requests through the test client (100 `/predict/eta`, 100 `/predict/cancel-risk`; service-side latency):

{md_table(pd.DataFrame([[lat['count'], lat['p50'], lat['p95'], lat['p99']]], columns=['requests', 'P50 (ms)', 'P95 (ms)', 'P99 (ms)']), floatfmt="{:.2f}")}

The P99 matters more than the average because the average hides the slowest requests: one request in a hundred that takes many times longer is invisible in the mean but is the one a customer waits for, and tail latency is what breaks timeouts and service-level objectives when thousands of orders arrive each hour.
"""
update_section("reports/partE_serving_and_responsible_ai.md", "monitoring", body,
               title="# Part E - Serving, MLOps, monitoring and responsible AI",
               order=("api", "packaging", "gates", "monitoring", "drift", "responsible"))
print("\nUpdated the monitoring block")
