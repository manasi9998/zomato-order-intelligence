"""Output guardrails: mask personal data and remove links whose domain is not on the allow-list."""
import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"zomato.example", "help.zomato.example"}      # sub-domains of an allowed domain are allowed too

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")              # sixteen digits, optionally grouped with spaces or dashes
_PHONE = re.compile(r"(?<!\d)(?:\+91[ -]?)?\d{10}(?!\d)")           # ten-digit mobile number, optional +91
_LINK = re.compile(r"(?:https?://|www\.)[^\s<>\"']+", re.I)


def mask_pii(text):
    text = _EMAIL.sub("[EMAIL]", text)
    text = _CARD.sub("[CARD]", text)          # cards first: a 16-digit number contains 10-digit substrings
    return _PHONE.sub("[PHONE]", text)


def domain_allowed(host):
    host = (host or "").lower()
    return any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


def strip_links(text):
    def repl(m):
        raw = m.group(0)
        trail = ""
        while raw and raw[-1] in ".,;:!?)":
            trail, raw = raw[-1] + trail, raw[:-1]
        host = urlparse(raw if "://" in raw else "http://" + raw).hostname
        return (raw if domain_allowed(host) else "[link removed]") + trail
    return _LINK.sub(repl, text)


def filter_output(text):
    return strip_links(mask_pii(text))
