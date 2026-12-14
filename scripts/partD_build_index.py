"""Part D task 2: build the persisted ChromaDB (cosine) index with ONE command.

Run from the repo root:  PYTHONPATH=. python scripts/partD_build_index.py
chroma_store/ is gitignored; this script rebuilds it. Updates the 'index' block of reports/partD_support_assistant.md.
"""
import random

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app import retrieval
from src.reporting import md_table, update_section

random.seed(42)
np.random.seed(42)
docs = retrieval.load_docs()
col, vectors = retrieval.build_index()           # asserts dimension 384 and unit length inside
dim, norm_err = vectors.shape[1], float(np.max(np.abs(np.linalg.norm(vectors, axis=1) - 1)))
print(f"Index built: {col.count()} documents, vector dimension {dim}, max |norm - 1| = {norm_err:.2e}")

len_text = max(len(d["text"]) for d in docs)
len_indexed = max(len(d["indexed"]) for d in docs)
splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0)
chunks_text = [len(splitter.split_text(d["text"])) for d in docs]
chunks_idx = [len(splitter.split_text(d["indexed"])) for d in docs]
assert all(c == 1 for c in chunks_text) and all(c == 1 for c in chunks_idx)
print(f"Longest policy text {len_text} chars, longest indexed string {len_indexed} chars; all {len(docs)} documents stay one chunk at chunk_size=300")

# metadata-filtered query: refund policies only
q = "My money has not come back after cancelling the order"
filtered = retrieval.dense_search(q, n=5, where={"category": "RF"})
print("Filtered query (category == RF):", [(i, round(s, 3)) for i, s in filtered])
unfiltered = retrieval.dense_search(q, n=3)
by_id = {d["doc_id"]: d for d in docs}
filt_table = md_table(__import__("pandas").DataFrame(
    [[i, by_id[i]["category"], round(s, 4), by_id[i]["indexed"]] for i, s in filtered],
    columns=["doc_id", "category", "similarity (1 - cosine distance)", "indexed string"]))

body = f"""## 2. Retrieval index (3 marks)

Corpus: `data/help_center.json`, {len(docs)} policy documents. Each document is indexed as the string `"<doc_id>: <text>"` (for example `{docs[15]['indexed'][:60]}...`) for every retriever and for the threshold guardrail, because customers quote policy identifiers and the identifier is part of what they search for.

Embedding: `{retrieval.EMBED_MODEL}`, normalised embeddings, the same model for documents and queries. Assertions that passed in `scripts/partD_build_index.py`: dimension = {dim} and every vector has unit length (largest |norm - 1| = {norm_err:.1e}, limit 1e-6).

### Why one document is one chunk

{md_table(__import__('pandas').DataFrame([
    ["longest policy text alone", len_text, "all 18 documents -> 1 chunk"],
    ['longest indexed string "<doc_id>: <text>"', len_indexed, "all 18 documents -> 1 chunk"],
], columns=["measure", "characters", "`RecursiveCharacterTextSplitter(chunk_size=300)` result"]))}

Both maximum lengths are far below the 300-character chunk size, so the splitter leaves every document whole. Splitting would only damage these self-contained policies: each is a single rule (an amount, a time limit, a condition) and cutting it would separate a condition from its consequence or the identifier from the text, producing fragments that no longer answer a question on their own.

### Chroma collection

Persisted ChromaDB collection `{retrieval.COLLECTION}`, created with `configuration={{"hnsw": {{"space": "cosine"}}}}` (Chroma's default is squared Euclidean distance, not cosine). Chroma returns a distance, so similarity = 1 - distance. Metadata per document: `{{"category": <the two letters after ZPOL->}}`. The folder `chroma_store/` is listed in `.gitignore`; `scripts/partD_build_index.py` rebuilds it.

Collection count: **{col.count()}**

Query restricted by metadata (`where={{"category": "RF"}}`, refund policies only) for: "{q}"

{filt_table}

Without the filter the best match would be {unfiltered[0][0]} (similarity {unfiltered[0][1]:.3f}); with the filter only the three refund policies can be returned.
"""
update_section("reports/partD_support_assistant.md", "index", body)
print("Updated the index block of reports/partD_support_assistant.md")
