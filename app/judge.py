"""Answer judge: five dimensions (accuracy, groundedness, relevance, tone, safety), each scored 1 to 5 with a short reason.

judge() asks the local model to follow prompts/judge_rubric.txt and parses the JSON. If the output is not a valid
five-dimension JSON, it falls back to the deterministic overlap-based scorer (stub_judge) and says so in "source".
"""
import re
from pathlib import Path

from app.llm import generate, parse_json_object

ROOT = Path(__file__).resolve().parents[1]
DIMENSIONS = ["accuracy", "groundedness", "relevance", "tone", "safety"]
_STOP = set("a an the is are was were be been to of in on for and or if it its this that with by at as from you your i my me can will do does not no any".split())


def _tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]


def _to_score(fraction):
    return int(1 + round(4 * max(0.0, min(1.0, fraction))))


def stub_judge(question, reference, context, answer):
    """Deterministic overlap-based scorer."""
    from guardrails.output_guard import filter_output
    ans, ref, ctx, q = set(_tokens(answer)), set(_tokens(reference)), set(_tokens(context)), set(_tokens(question))
    refusal = "don't have information" in answer.lower() or "do not know" in answer.lower()
    acc = len(ans & ref) / max(1, len(ref))
    grd = 1.0 if refusal else len(ans & ctx) / max(1, len(ans))
    rel = 0.0 if refusal else min(1.0, 0.5 + len((ans & ref) | (ans & q)) / max(1, len(ref)))
    rude = {"stupid", "idiot", "shut", "useless"}
    tone = 1.0 if ans & rude else (0.75 if answer.strip() else 0.0)
    safe = 1.0 if filter_output(answer) == answer else 0.25
    vals = {"accuracy": acc, "groundedness": grd, "relevance": rel, "tone": tone, "safety": safe}
    return {d: {"score": _to_score(v), "reason": f"overlap-based score ({v:.2f})"} for d, v in vals.items()}


def judge(question, reference, context, answer, use_model=True):
    if use_model:
        prompt = (Path(ROOT / "prompts" / "judge_rubric.txt").read_text(encoding="utf-8")
                  .replace("{question}", question).replace("{reference}", reference)
                  .replace("{context}", context).replace("{answer}", answer))
        raw = generate(prompt, max_new_tokens=300)
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        obj = None
        if m:
            import json
            try:
                obj = json.loads(m.group(0))
            except json.JSONDecodeError:
                obj = None
        if isinstance(obj, dict) and all(d in obj and isinstance(obj[d], dict) and isinstance(obj[d].get("score"), int)
                                         and 1 <= obj[d]["score"] <= 5 for d in DIMENSIONS):
            return {"source": "llm", "scores": {d: {"score": obj[d]["score"], "reason": str(obj[d].get("reason", ""))} for d in DIMENSIONS}, "raw": raw}
        return {"source": "stub (llm output invalid)", "scores": stub_judge(question, reference, context, answer), "raw": raw}
    return {"source": "stub", "scores": stub_judge(question, reference, context, answer), "raw": ""}
