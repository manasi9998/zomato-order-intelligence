"""Grounded answers with a similarity-threshold guardrail.

answer(question): top dense cosine similarity below the threshold -> return the refusal string WITHOUT generating;
otherwise retrieve with the best retriever (models/rag_config.json), build the augmented prompt and generate.
"""
import json
from pathlib import Path

from app import retrieval

ROOT = Path(__file__).resolve().parents[1]
REFUSAL = "I don't have information about that. Please contact support."
PROMPT_PATH = ROOT / "prompts" / "rag_answer.txt"
CONFIG_PATH = ROOT / "models" / "rag_config.json"
TOP_K = 2                                      # documents placed in the prompt


def load_config():
    cfg = {"retriever": "hybrid+rerank", "similarity_threshold": 0.35}
    if CONFIG_PATH.exists():
        cfg.update(json.load(open(CONFIG_PATH)))
    return cfg


def build_prompt(question, doc_ids):
    by_id = {d["doc_id"]: d["indexed"] for d in retrieval.load_docs()}
    context = "\n".join(by_id[i] for i in doc_ids)
    return PROMPT_PATH.read_text(encoding="utf-8").replace("{context}", context).replace("{question}", question)


def answer(question, retriever=None, threshold=None):
    """Returns {answer, refused, sources, top_similarity, threshold, retriever}."""
    from app.llm import generate
    cfg = load_config()
    retriever = retriever or cfg["retriever"]
    threshold = cfg["similarity_threshold"] if threshold is None else threshold
    try:
        top_sim = retrieval.dense_search(question, 1)[0][1]
    except Exception:                          # index not built (for example inside a container without chroma_store)
        return {"answer": REFUSAL, "refused": True, "sources": [], "top_similarity": None,
                "threshold": threshold, "retriever": retriever, "note": "index unavailable"}
    if top_sim < threshold:
        return {"answer": REFUSAL, "refused": True, "sources": [], "top_similarity": top_sim,
                "threshold": threshold, "retriever": retriever}
    doc_ids = [d for d, _ in retrieval.search(question, retriever, TOP_K)]
    text = generate(build_prompt(question, doc_ids), max_new_tokens=100)
    return {"answer": text, "refused": False, "sources": doc_ids, "top_similarity": top_sim,
            "threshold": threshold, "retriever": retriever}
