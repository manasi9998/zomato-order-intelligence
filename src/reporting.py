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
