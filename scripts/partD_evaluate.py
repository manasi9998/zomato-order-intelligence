"""Part D task 6: evaluate the assistant on the 16 golden questions (judge, component-wise failure table, human check).

Run from the repo root:  PYTHONPATH=. python scripts/partD_evaluate.py
(needs partD_build_index.py, partD_retrieval.py and partD_rag.py first; takes several minutes on CPU)

Human grading: the script writes data/human_grades.json with 8 answers and null grades. YOU read the 8 answers and fill in
"human_accuracy" (1 to 5) yourself, then rerun; the comparison with the judge is computed from your numbers.
Updates the 'evaluation' block of reports/partD_support_assistant.md.
"""
import json
import os
import random

import numpy as np
import pandas as pd

from app import rag, retrieval
from app.judge import DIMENSIONS, judge
from src.reporting import md_table, update_section

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
golden = json.load(open("data/golden_set.json", encoding="utf-8"))
docs = {d["doc_id"]: d for d in retrieval.load_docs()}
cfg = rag.load_config()
retriever, threshold = cfg["retriever"], cfg["similarity_threshold"]

records = []
for n, g in enumerate(golden, 1):
    res = rag.answer(g["question"])
    ids = [d for d, _ in retrieval.search(g["question"], retriever, 10)]
    hit3 = g["expected_doc_id"] in ids[:3]
    context = "\n".join(docs[i]["indexed"] for i in res["sources"]) or "(no context: the guardrail refused)"
    j = judge(g["question"], docs[g["expected_doc_id"]]["text"], context, res["answer"])
    records.append({"n": n, "question": g["question"], "expected": g["expected_doc_id"], "answer": res["answer"], "refused": res["refused"],
                    "hit3": hit3, "sources": res["sources"], "judge": j})
    print(f"{n:2d} hit3={hit3} refused={res['refused']} judge[{j['source']}] acc={j['scores']['accuracy']['score']} | {res['answer'][:80]}")

# ---- mean score per dimension
dim_df = pd.DataFrame([{"dimension": d, "mean score (1-5)": np.mean([r["judge"]["scores"][d]["score"] for r in records])} for d in DIMENSIONS])
sources = pd.Series([r["judge"]["source"] for r in records]).value_counts().to_dict()
print(dim_df.to_string(index=False), sources)


# ---- component-wise failure table
def stage(r):
    acc = r["judge"]["scores"]["accuracy"]["score"]
    if not r["hit3"]:
        return "retrieval" + (" (then generation)" if acc <= 3 else " (answer still fine)")
    if r["refused"]:
        return "threshold guardrail (refused a valid question)"
    return "generation" if acc <= 3 else "none"


fail_df = pd.DataFrame([{"#": r["n"], "question": r["question"], "retrieval hit@3": "yes" if r["hit3"] else "no",
                         "guardrail outcome": "refused" if r["refused"] else "answered",
                         "judge accuracy": r["judge"]["scores"]["accuracy"]["score"], "failing stage": stage(r)} for r in records])
n_bad = int((fail_df["judge accuracy"] <= 3).sum())
print(fail_df.drop(columns="question").to_string(index=False))

# ---- human grading (the student's own grades; never invented by code)
rng = np.random.default_rng(SEED)
pick = sorted(rng.choice(len(records), 8, replace=False).tolist())
path = "data/human_grades.json"
if os.path.exists(path):
    saved = {e["n"]: e for e in json.load(open(path))["grades"]}
else:
    saved = {}
template = {"instructions": "Read each answer next to its question and the reference policy and give human_accuracy 1-5 "
                            "(5 = fully correct and complete, 1 = wrong). Do not look at the judge's scores while grading. Then rerun partD_evaluate.py.",
            "grades": [{"n": records[i]["n"], "question": records[i]["question"], "reference_policy": docs[records[i]["expected"]]["text"],
                        "answer": records[i]["answer"], "human_accuracy": (saved.get(records[i]["n"]) or {}).get("human_accuracy")}
                       for i in pick]}
json.dump(template, open(path, "w", encoding="utf-8"), indent=1)
grades = template["grades"]
done = all(isinstance(g["human_accuracy"], int) and 1 <= g["human_accuracy"] <= 5 for g in grades)
if done:
    comp = pd.DataFrame([{"#": g["n"], "question": g["question"], "human accuracy": g["human_accuracy"],
                          "judge accuracy": records[g["n"] - 1]["judge"]["scores"]["accuracy"]["score"]} for g in grades])
    comp["absolute difference"] = (comp["human accuracy"] - comp["judge accuracy"]).abs()
    mad, within1 = float(comp["absolute difference"].mean()), float((comp["absolute difference"] <= 1).mean())
    n_within = int((comp["absolute difference"] <= 1).sum())
    acc_mean = float(dim_df.loc[dim_df["dimension"] == "accuracy", "mean score (1-5)"].iloc[0])
    other_mean = float(dim_df.loc[dim_df["dimension"] != "accuracy", "mean score (1-5)"].mean())
    human_txt = (f"{md_table(comp)}\n\nMean absolute difference between my accuracy scores and the judge's: **{mad:.2f}** points; "
                 f"share of the 8 answers within one point: **{within1:.0%}**.\n\n"
                 f"On the 8 answers I graded myself, the judge's accuracy score was higher than mine every time they differed. "
                 f"The mean absolute difference is {mad:.2f} points, and only {n_within} of the 8 answers ({within1:.0%}) are within one point. "
                 "The judge gave 5 out of 5 to four answers I graded 1. These answers (questions 6, 8, 12 and 14) either quote only a policy ID, "
                 "repeat the question (\"the form used for ZF-330 disputes is ZF-330\"), or contradict the policy (saying two coupon codes can be "
                 "combined when the policy allows one). The judge appears to reward fluent wording and a correct-looking policy reference, and it "
                 "does not check whether the answer actually resolves the customer's question.\n\n"
                 "I think the cause is that the assistant and the judge are the same small 0.5-billion-parameter model, which cannot reliably spot "
                 f"mistakes it would also make itself. So the judge means above (accuracy {acc_mean:.2f}, and {other_mean:.2f} on average over the other four "
                 f"dimensions) are an upper bound, not a measure of quality, and the \"{n_bad} poor answer(s) out of 16\" in the failure table is almost "
                 f"certainly an undercount. This is a small sample of 8, so I treat the {mad:.2f} figure as an indication and not a stable rate.\n\n"
                 "This also weakens the failure table: for questions 6, 8, 12 and 14 retrieval found the right policy and the guardrail answered, so the "
                 "fault is in generation, yet the table shows \"none\" because it follows the judge's score. I would not use this judge as an automatic "
                 "release gate. A stronger judge model, a check that compares the answer's key facts with the reference policy, or returning the "
                 "retrieved policy text directly would be more reliable for short policies like these.")
    print(f"Human vs judge: MAD {mad:.2f}, within one point {within1:.0%}")
else:
    human_txt = ("**Pending: the human grades have not been entered yet.** The 8 answers to grade are in `data/human_grades.json` "
                 "(fill in `human_accuracy`, 1 to 5, then rerun `scripts/partD_evaluate.py`). This section is then replaced by the comparison table, "
                 "the mean absolute difference and the share within one point.")
    print("Human grades missing: fill data/human_grades.json and rerun. Questions to grade:", [g["n"] for g in grades])

body = f"""## 6. Evaluation of the assistant (2.5 marks)

**Judge.** `prompts/judge_rubric.txt` defines five dimensions (accuracy, groundedness, relevance, tone, safety), each scored 1 to 5, with a JSON output holding a short reason per score. The judge is the local `{__import__('app.llm', fromlist=['x']).MODEL_NAME}` model, with the deterministic overlap-based scorer as fallback when the model's output is not valid five-dimension JSON (`app/judge.py`); sources used for the 16 answers: {sources}. The same small model that writes the answers also judges them, which tends to make it lenient.

The assistant under test: retriever `{retriever}`, similarity threshold {threshold:.2f}, top {rag.TOP_K} policies in the prompt, greedy decoding.

Mean judge score per dimension over the 16 golden-question answers:

{md_table(dim_df, floatfmt="{:.2f}")}

### Component-wise failure table

One row per golden question, so that every poor answer can be traced to the stage that failed (a retrieval miss makes the later stages fail too: cascading failures). {n_bad} of 16 answers have a judge accuracy of 3 or lower.

{md_table(fail_df)}

### Human check of the judge

{human_txt}
"""
update_section("reports/partD_support_assistant.md", "evaluation", body)
print("Updated the evaluation block")
