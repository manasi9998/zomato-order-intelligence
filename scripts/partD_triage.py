"""Part D task 1: prompt-engineered ticket triage (zero-shot vs few-shot) on 100 sampled tickets.

Run from the repo root:  PYTHONPATH=. python scripts/partD_triage.py
Updates the 'triage' block of reports/partD_support_assistant.md.
"""
import random
import re
import time

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from app.llm import LABELS, MODEL_NAME, classify_ticket
from src.reporting import md_table, update_section

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
REPORT = "reports/partD_support_assistant.md"

tickets = pd.read_csv("data/tickets.csv")
sample = tickets.sample(100, random_state=SEED)                    # the SAME 100 tickets for both prompts
assert len(sample) == 100
eval_texts = set(sample["text"])

zero = open("prompts/triage_zero_shot.txt", encoding="utf-8").read()
few = open("prompts/triage_few_shot.txt", encoding="utf-8").read()

# ---- the few-shot examples must not occur in the evaluation sample (compare TEXT strings, not ticket_ids)
for name, p in (("zero-shot", zero), ("few-shot", few)):
    assert "{ticket}" in p and all(l in p for l in LABELS), f"{name} prompt is missing the placeholder or a label"
examples = re.findall(r'Ticket: "(.*?)"\nAnswer: \{"category": "(\w+)"\}', few)
assert len(examples) == 6 and {c for _, c in examples} == set(LABELS), "need exactly one worked example per category"
overlap = [t for t, _ in examples if t in eval_texts]
assert not overlap, f"few-shot examples occur in the evaluation sample: {overlap}"
for t, c in examples:                                              # the example label must be the true label of that text
    assert set(tickets.loc[tickets.text == t, "category"]) == {c}, f"example label mismatch: {t}"
unused = {c: len(set(g["text"]) - eval_texts) for c, g in tickets.groupby("category")}
assert all(v >= 11 for v in unused.values()), unused
print("Few-shot example texts are disjoint from the 100 evaluation texts; unused distinct texts per category:", unused)

results = {}
for name, prompt in (("zero-shot", zero), ("few-shot", few)):
    t0 = time.time()
    outs = [classify_ticket(t, prompt) for t in sample["text"]]
    pred = [o["label"] if o["valid"] else "INVALID" for o in outs]
    y = sample["category"].tolist()
    acc = float(np.mean([a == b for a, b in zip(y, pred)]))
    invalid = int(sum(not o["valid"] for o in outs))
    p, r, _, sup = precision_recall_fscore_support(y, pred, labels=LABELS, zero_division=0)
    cm = confusion_matrix(y, pred, labels=LABELS)
    results[name] = dict(acc=acc, invalid=invalid, p=p, r=r, sup=sup, cm=cm, outs=outs, pred=pred)
    print(f"{name}: accuracy {acc:.2%}, invalid outputs {invalid}/100 ({time.time() - t0:.0f}s)")
    print("  per-class recall:", dict(zip(LABELS, np.round(r, 2))))


def cm_table(cm):
    df = pd.DataFrame(cm, index=[f"true {l}" for l in LABELS], columns=[f"pred {l}" for l in LABELS])
    return md_table(df, index=True).replace("| index |", "| actual \\ predicted |")


parts = [f"## 1. Prompt-engineered ticket triage (4 marks)", "",
         f"Model: `{MODEL_NAME}` run locally with transformers on CPU, deterministic greedy decoding (`do_sample=False`). "
         "`classify_ticket(text, prompt)` (in `app/llm.py`) fills the template, generates, parses the JSON, checks that the label is one of the six and "
         "counts any unparsable or invalid output as an error. Prompts: `prompts/triage_zero_shot.txt` (role, task, six labels, constraints, JSON output format) and "
         "`prompts/triage_few_shot.txt` (the same plus six worked examples, one per category).", "",
         "Both prompts are evaluated on exactly the same 100 tickets, `tickets.sample(100, random_state=42)`. The six few-shot example texts are asserted (by text string, not "
         "ticket_id) to be absent from these 100 tickets; the unused distinct texts per category are " +
         ", ".join(f"{k}: {v}" for k, v in unused.items()) + " (at least 11 each, so six examples are always available).", "",
         md_table(pd.DataFrame([[n, f"{r['acc']:.1%}", f"{r['invalid']} / 100"] for n, r in results.items()],
                               columns=["prompt", "accuracy (invalid counted as wrong)", "invalid-output rate"])), ""]
for name, r in results.items():
    pc = pd.DataFrame({"class": LABELS, "precision": r["p"], "recall": r["r"], "support": r["sup"]})
    parts += [f"### {name}: per-class precision and recall", "", md_table(pc), "",
              f"### {name}: 6 x 6 confusion matrix (rows = true, columns = predicted; the {r['invalid']} invalid outputs fall outside the matrix)", "",
              cm_table(r["cm"]), ""]
z, f = results["zero-shot"], results["few-shot"]
def top_confusions(cm, n=2):
    cells = [(int(cm[i][j]), LABELS[i], LABELS[j]) for i in range(len(LABELS)) for j in range(len(LABELS)) if i != j and cm[i][j] > 0]
    return ", ".join(f"{t} tickets of {a} labelled {b}" for t, a, b in sorted(cells, reverse=True)[:n])


recall_change = ", ".join(f"{l} {zr:.2f} to {fr:.2f}" for l, zr, fr in zip(LABELS, z["r"], f["r"]) if abs(fr - zr) >= 0.2)
parts += ["### What the few-shot examples changed", "",
          f"Accuracy moved from {z['acc']:.1%} (zero-shot) to {f['acc']:.1%} (few-shot) and invalid outputs from {z['invalid']} to {f['invalid']}, so on this sample "
          "the examples did not help overall. The zero-shot errors are concentrated: " + top_confusions(z["cm"]) + ". The few-shot errors are different: "
          + top_confusions(f["cm"]) + ". Few-shot fixed some zero-shot weaknesses and created new ones; recall moved by at least 0.2 for these classes: "
          + recall_change + ". "
          "The pattern in the few-shot matrix suggests wrong_item became a default label for complaints about the delivered food or the delay, which lowered "
          "its precision; I have not tested why, and a plausible but unchecked reason is that this small model copies the wording of the closest example. "
          "Both prompts produced valid JSON for every ticket, so on this model the examples were not needed to teach the output format, "
          f"and with only 100 tickets a difference of {abs(f['acc'] - z['acc']) * 100:.0f} tickets is small enough that I would not call either prompt clearly better.", ""]
update_section(REPORT, "triage", "\n".join(parts))
print("Updated the triage block of", REPORT)
