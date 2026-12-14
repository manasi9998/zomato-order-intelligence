"""Tiny helpers for writing Markdown reports from scripts."""
import numpy as np
import pandas as pd


def md_table(df, floatfmt="{:.4f}", index=False):
    if index:
        df = df.reset_index()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


class Report:
    def __init__(self):
        self.parts = []

    def add(self, *parts):
        self.parts.extend(parts)

    def write(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.parts) + "\n")


def update_section(path, key, body, title="# Part D - Support assistant: triage, retrieval-augmented answers, guardrails and evaluation",
                   order=("triage", "index", "retrieval", "rag", "guardrails", "evaluation")):
    """Replace (or create) the block <!-- BEGIN key --> ... <!-- END key --> in a report that several scripts share.
    Every script owns exactly one block, so the scripts can be run in any order and re-run safely."""
    import os
    import re

    def block(k, text):
        return f"<!-- BEGIN {k} -->\n{text}\n<!-- END {k} -->"

    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            content = f.read()
    else:
        content = title + "\n\n" + "\n\n".join(block(k, "(not generated yet)") for k in order) + "\n"
    pat = re.compile(rf"<!-- BEGIN {re.escape(key)} -->.*?<!-- END {re.escape(key)} -->", re.DOTALL)
    if pat.search(content):
        content = pat.sub(lambda m: block(key, body.strip("\n")), content)
    else:
        content = content.rstrip("\n") + "\n\n" + block(key, body.strip("\n")) + "\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
