"""Local language model access (free path: Qwen2.5-0.5B-Instruct through Hugging Face transformers, CPU).

Everything that calls the model goes through generate(), which uses deterministic greedy decoding
(do_sample=False; temperature=0 together with sampling would raise an error in transformers).
"""
import json
import re

import torch

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]
_STATE = {}


def _load():
    if "model" not in _STATE:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.manual_seed(42)
        _STATE["tok"] = AutoTokenizer.from_pretrained(MODEL_NAME)
        _STATE["model"] = AutoModelForCausalLM.from_pretrained(MODEL_NAME).eval()
    return _STATE["tok"], _STATE["model"]


def generate(user_prompt, max_new_tokens=80, system=None):
    """Greedy generation for one user message; returns only the newly generated text."""
    tok, model = _load()
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user_prompt}]
    # transformers 5.x: apply_chat_template returns a BatchEncoding, so ask for a dict and pass it as **inputs
    inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                             top_p=None, top_k=None, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def parse_json_object(text):
    """First {...} block in the text parsed as JSON, or None."""
    m = re.search(r"\{.*?\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def classify_ticket(text, prompt):
    """Run the triage prompt (a template containing {ticket}) on one ticket.
    Returns {"label", "valid", "raw"}; unparsable output or a label outside the six counts as invalid (label None)."""
    raw = generate(prompt.replace("{ticket}", text.strip()), max_new_tokens=24)
    obj = parse_json_object(raw)
    label = obj.get("category") if obj else None
    if isinstance(label, str):
        label = label.strip()
    valid = label in LABELS
    return {"label": label if valid else None, "valid": valid, "raw": raw}
