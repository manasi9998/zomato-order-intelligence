"""Part D task 4: similarity-threshold guardrail - sweep, choose, save, demonstrate.

Run from the repo root:  PYTHONPATH=. python scripts/partD_rag.py   (needs partD_build_index.py and partD_retrieval.py first)
Updates models/rag_config.json (similarity_threshold) and the 'rag' block of reports/partD_support_assistant.md.
"""
import json
import random

import numpy as np
import pandas as pd

from app import rag, retrieval
from src.reporting import md_table, update_section

random.seed(42)
np.random.seed(42)
golden = json.load(open("data/golden_set.json", encoding="utf-8"))
oos = json.load(open("data/oos_questions.json", encoding="utf-8"))
assert len(oos) >= 8 and sum(o["type"] == "near-domain" for o in oos) >= 3 and sum(o["type"] == "far-domain" for o in oos) >= 3

g_sim = np.array([retrieval.dense_search(g["question"], 1)[0][1] for g in golden])
o_sim = np.array([retrieval.dense_search(o["question"], 1)[0][1] for o in oos])
sim_tab = pd.DataFrame({"question": [g["question"] for g in golden] + [o["question"] for o in oos],
                        "set": ["golden"] * len(golden) + [o["type"] for o in oos],
                        "top dense similarity": np.concatenate([g_sim, o_sim])}).sort_values("top dense similarity", ascending=False)
print(sim_tab.to_string(index=False))

rows = []
for th in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
    answered_g = float(np.mean(g_sim >= th))
    refused_o = float(np.mean(o_sim < th))
    combined = (answered_g * len(golden) + refused_o * len(oos)) / (len(golden) + len(oos))
    rows.append({"threshold": th, "golden answered": answered_g, "out-of-scope refused": refused_o, "combined correct-behaviour rate": combined})
sweep = pd.DataFrame(rows)
best_th = float(sweep.loc[sweep["combined correct-behaviour rate"].idxmax(), "threshold"])      # idxmax = first = lowest on ties
print(sweep.to_string(index=False)); print("Chosen threshold:", best_th)

cfg = json.load(open("models/rag_config.json"))
cfg["similarity_threshold"] = best_th
json.dump(cfg, open("models/rag_config.json", "w"), indent=2)

demo = []
for q in ("My food came 40 minutes later than promised, do I get anything?", "What is the capital of France?"):
    r = rag.answer(q)
    demo.append([q, r["refused"], f"{r['top_similarity']:.3f}", ", ".join(r["sources"]) or "-", r["answer"]])
    print(f"Q: {q}\n   refused={r['refused']} top_sim={r['top_similarity']:.3f} -> {r['answer']}")
assert rag.answer("What is the capital of France?")["answer"] == "I don't have information about that. Please contact support."

body = f"""## 4. Grounded answers and a similarity-threshold guardrail (2.5 marks)

**Grounded answer.** `prompts/rag_answer.txt` is an augmented prompt with a role (policy assistant), the instruction *"Answer only using the context below. If the answer is not in the context, say you do not know"*, the retrieved context and the question. `answer(question)` in `app/rag.py` retrieves with the best retriever from section 3 (`{cfg['retriever']}`, stored in `models/rag_config.json`), places the top {rag.TOP_K} policies in the prompt and generates with the local model (greedy decoding).

**Out-of-scope questions.** `data/oos_questions.json` holds 8 questions that no policy answers: {sum(o['type'] == 'near-domain' for o in oos)} near-domain (food-delivery vocabulary, content not in the corpus, e.g. "Do you deliver to London?") and {sum(o['type'] == 'far-domain' for o in oos)} far-domain (e.g. "What is the capital of France?").

**Guardrail.** If the top dense cosine similarity (1 - distance from the cosine Chroma collection) is below a threshold, `answer()` returns exactly `{rag.REFUSAL}` and does not generate.

Top dense similarity of every question (golden questions are the ones that should be answered, the others should be refused):

{md_table(sim_tab, floatfmt="{:.3f}")}

Threshold sweep (golden answered = share of the 16 golden questions with similarity >= threshold; refused = share of the 8 out-of-scope questions below it; combined = (golden answered + out-of-scope refused) / 24):

{md_table(sweep, floatfmt="{:.3f}")}

Chosen threshold: **{best_th:.2f}**, the highest combined rate (ties go to the lower threshold); it is saved in `models/rag_config.json`.

A threshold that is too low lets weakly related questions through, so the model is asked to answer from irrelevant context and may invent a policy (a confident wrong answer about money or deadlines); a threshold that is too high refuses real policy questions that are simply phrased differently from the policy text, sending customers to support for answers the corpus holds. The cut is a trade-off, and with only {len(golden) + len(oos)} labelled questions the chosen value is a rough estimate, not a precise one.

Demonstration through `answer()`:

{md_table(pd.DataFrame(demo, columns=["question", "refused", "top similarity", "sources", "answer"]))}
"""
update_section("reports/partD_support_assistant.md", "rag", body)
print("Updated the rag block")
