"""Help-centre retrieval: ChromaDB (cosine) dense index, BM25, reciprocal-rank-fusion hybrid and a cross-encoder re-ranker.

Every retriever works on the indexed string "<doc_id>: <text>" because customers quote policy identifiers and the
identifier is part of what they search for.
"""
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HELP_CENTER = ROOT / "data" / "help_center.json"
CHROMA_DIR = ROOT / "chroma_store"
COLLECTION = "help_center"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"      # 384-dimensional
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RRF_K = 60
_STATE = {}


def load_docs():
    docs = json.load(open(HELP_CENTER, encoding="utf-8"))
    for d in docs:
        d["indexed"] = f"{d['doc_id']}: {d['text']}"
        d["category"] = d["doc_id"].split("-")[1]            # the two letters after ZPOL-
    return docs


def tokenize(text):
    """Split on anything that is not a letter or digit, so ZPOL-GC-04 -> zpol, gc, 04."""
    return re.findall(r"[a-z0-9]+", text.lower())


def embedder():
    if "emb" not in _STATE:
        from sentence_transformers import SentenceTransformer
        _STATE["emb"] = SentenceTransformer(EMBED_MODEL)
    return _STATE["emb"]


def embed(texts):
    """Normalised embeddings; the same model is used for documents and queries."""
    return embedder().encode(list(texts), normalize_embeddings=True, convert_to_numpy=True)


def build_index():
    """(Re)build the persisted Chroma collection with cosine distance. Returns (collection, vectors)."""
    import chromadb
    docs = load_docs()
    vectors = embed([d["indexed"] for d in docs])
    assert vectors.shape == (len(docs), 384), vectors.shape
    assert np.all(np.abs(np.linalg.norm(vectors, axis=1) - 1) < 1e-6), "embeddings are not unit length"
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}})
    col.add(ids=[d["doc_id"] for d in docs], embeddings=vectors.tolist(), documents=[d["indexed"] for d in docs],
            metadatas=[{"category": d["category"]} for d in docs])
    return col, vectors


def collection():
    if "col" not in _STATE:
        import chromadb
        _STATE["col"] = chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection(COLLECTION)
    return _STATE["col"]


def dense_search(query, n=10, where=None):
    """[(doc_id, cosine similarity)] best first. Chroma returns a distance; for a cosine collection similarity = 1 - distance."""
    res = collection().query(query_embeddings=embed([query]).tolist(), n_results=n, where=where)
    return [(i, 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0])]


def _bm25():
    if "bm25" not in _STATE:
        from rank_bm25 import BM25Okapi
        docs = load_docs()
        _STATE["bm25_ids"] = [d["doc_id"] for d in docs]
        _STATE["bm25"] = BM25Okapi([tokenize(d["indexed"]) for d in docs])
    return _STATE["bm25"], _STATE["bm25_ids"]


def bm25_search(query, n=10):
    """[(doc_id, score)] best first, only documents with a positive score."""
    bm25, ids = _bm25()
    scores = bm25.get_scores(tokenize(query))
    order = np.argsort(-scores, kind="stable")
    return [(ids[i], float(scores[i])) for i in order[:n] if scores[i] > 0]


def hybrid_search(query, n=10):
    """Reciprocal rank fusion of the dense top 10 and BM25 top 10: score = 1/(k + rank_dense) + 1/(k + rank_bm25), k = 60."""
    score = {}
    for ranking in (dense_search(query, 10), bm25_search(query, 10)):
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            score[doc_id] = score.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)
    return sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def rerank_search(query, n=10):
    """The hybrid top 10 re-ordered by a cross-encoder."""
    if "ce" not in _STATE:
        from sentence_transformers import CrossEncoder
        _STATE["ce"] = CrossEncoder(RERANK_MODEL)
    by_id = {d["doc_id"]: d["indexed"] for d in load_docs()}
    cand = [doc_id for doc_id, _ in hybrid_search(query, 10)]
    scores = _STATE["ce"].predict([(query, by_id[i]) for i in cand])
    order = np.argsort(-np.asarray(scores), kind="stable")
    return [(cand[i], float(scores[i])) for i in order][:n]


METHODS = {"dense": dense_search, "bm25": bm25_search, "hybrid": hybrid_search, "hybrid+rerank": rerank_search}


def search(query, method="hybrid+rerank", n=10):
    return METHODS[method](query, n)
