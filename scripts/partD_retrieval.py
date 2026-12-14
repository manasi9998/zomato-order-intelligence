"""Part D task 3: compare four retrievers on the 16 golden questions.

Run from the repo root:  PYTHONPATH=. python scripts/partD_retrieval.py   (needs scripts/partD_build_index.py first)
Writes models/rag_config.json (best retriever) and updates the 'retrieval' block of reports/partD_support_assistant.md.
"""
import json
import random

import numpy as np
import pandas as pd

from app import retrieval
from src.reporting import md_table, update_section

random.seed(42)
np.random.seed(42)
golden = json.load(open("data/golden_set.json", encoding="utf-8"))
METHODS = list(retrieval.METHODS)                       # dense, bm25, hybrid, hybrid+rerank
LABEL = {"dense": "(a) dense", "bm25": "(b) BM25", "hybrid": "(c) hybrid RRF (k=60)", "hybrid+rerank": "(d) hybrid + cross-encoder"}

ranks = {m: [] for m in METHODS}
for g in golden:
    for m in METHODS:
        ids = [d for d, _ in retrieval.search(g["question"], m, 10)]
        ranks[m].append(ids.index(g["expected_doc_id"]) + 1 if g["expected_doc_id"] in ids else None)

table = pd.DataFrame({"#": range(1, len(golden) + 1), "question": [g["question"] for g in golden],
                      "expected": [g["expected_doc_id"] for g in golden],
                      **{LABEL[m]: [r if r else "miss" for r in ranks[m]] for m in METHODS}})
metrics = pd.DataFrame([{"retriever": LABEL[m],
                         "Hit Rate@3": float(np.mean([r is not None and r <= 3 for r in ranks[m]])),
                         "MRR": float(np.mean([1 / r if r else 0.0 for r in ranks[m]]))} for m in METHODS])
print(table.drop(columns="question").to_string(index=False))
print(metrics.to_string(index=False))

# best retriever for the assistant: highest MRR, then Hit Rate@3, then the order above
best_idx = int(metrics.sort_values(["MRR", "Hit Rate@3"], ascending=False, kind="stable").index[0])
best = METHODS[best_idx]
cfg_path = "models/rag_config.json"
try:
    cfg = json.load(open(cfg_path))
except FileNotFoundError:
    cfg = {}
cfg["retriever"] = best
json.dump(cfg, open(cfg_path, "w"), indent=2)
print("Best retriever:", best)

# ---- failure analyses (the asserts keep the prose honest if the ranks ever change)
R = lambda m, q: ranks[m][q - 1]
assert R("dense", 13) > 3 and R("bm25", 13) == 1                                           # identifier question
assert R("bm25", 5) is None and R("dense", 5) > 3 and all((R(m, 5) or 99) > 3 for m in METHODS)   # nobody fixes it
assert R("bm25", 10) is None and R("dense", 10) == 1 and R("hybrid", 10) > 3 and R("hybrid+rerank", 10) == 1
assert R("bm25", 1) > 3 and R("dense", 1) <= 3
fail_pairs = [(g["question"], LABEL[m], ranks[m][i]) for i, g in enumerate(golden) for m in METHODS if not ranks[m][i] or ranks[m][i] > 3]
fa = f"""### Failure analyses

Cases where a retriever puts the expected document outside the top 3: {len(fail_pairs)} (question, retriever) pairs in the table above.

1. **Q13 "What does ZPOL-GC-04 say?" - missing exact term; BM25 fixes it.** The dense retriever ranks ZPOL-GC-04 only {R('dense', 13)}th: the query has no meaning beyond an identifier, and a sentence embedding captures meaning, not exact tokens. BM25 splits the identifier into `zpol`, `gc`, `04` and finds the one document that contains `gc` and `04` (rank {R('bm25', 13)}); the hybrid ranks it {R('hybrid', 13)} and the re-ranked list {R('hybrid+rerank', 13)}. This is why the identifier is part of the indexed string.
2. **Q5 "The delivery partner is not picking up calls" - vocabulary mismatch that no retriever fixes.** The policy ZPOL-DL-02 says "the rider cannot be reached for 10 minutes", but the customer says "delivery partner" and "picking up calls". Dense ranks it {R('dense', 5)}th, BM25 finds no match at all (no shared content word), the hybrid ranks it {R('hybrid', 5)}th and the cross-encoder {R('hybrid+rerank', 5)}th, so every retriever misses the top 3. A query rewrite step (the LLM turns the question into policy vocabulary) or an alias list (delivery partner = rider, picking up calls = reached) would fix it.
3. **Q10 "The dal was spoiled, until when can I complain?" - vocabulary mismatch; dense and the re-ranker fix it.** The policy ZPOL-QL-01 talks about "food quality complaints"; "spoiled" and "dal" appear nowhere, and "complain" does not match "complaints" without stemming, so BM25 returns no match (miss). Dense ranks it first ({R('dense', 10)}), but the fusion lets BM25's noise push it to rank {R('hybrid', 10)} in the hybrid list; the cross-encoder reads the pair and restores rank {R('hybrid+rerank', 10)}.
4. **Q1 "I never received the paneer roll I paid for, can I get compensated?" - vocabulary mismatch; dense fixes it.** The policy ZPOL-RF-01 says "refunds for wrong or missing items", the customer says "never received" and "compensated". BM25 ranks it {R('bm25', 1)}th and the cross-encoder {R('hybrid+rerank', 1)}th (a general web-search re-ranker does not link "never received" with "missing items"), while dense, which captures the meaning, ranks it {R('dense', 1)}nd.
"""

body = f"""## 3. Retrieval strategies and measurement (5 marks)

Four retrievers over the 18 indexed strings `"<doc_id>: <text>"`, evaluated on the 16 golden questions:

- (a) **dense**: cosine similarity in the Chroma collection (`{retrieval.EMBED_MODEL}`);
- (b) **BM25** (`rank-bm25` Okapi: term frequency, inverse document frequency, length normalisation) over tokens from `re.findall(r"[a-z0-9]+", text.lower())`, so `ZPOL-GC-04` becomes `zpol`, `gc`, `04`; only documents with a positive score are returned;
- (c) **hybrid**: reciprocal rank fusion of the dense top 10 and the BM25 top 10, score = 1/(k + rank_dense) + 1/(k + rank_bm25) with k = {retrieval.RRF_K};
- (d) **hybrid + cross-encoder**: the hybrid top 10 re-ordered by `{retrieval.RERANK_MODEL}`.

Rank at which `expected_doc_id` appears in each retriever's top 10 (`miss` = not in the top 10):

{md_table(table)}

Hit Rate@3 (share of questions with the expected document in the top 3) and Mean Reciprocal Rank (1/rank, 0 for a miss), computed from the table:

{md_table(metrics)}

The assistant uses **{LABEL[best]}** (highest MRR, ties broken by Hit Rate@3).

{fa}
"""
update_section("reports/partD_support_assistant.md", "retrieval", body)
print("Updated the retrieval block")
