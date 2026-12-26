"""Guardrails: PII redaction, blocked topics, JSON-schema repair.

Redaction runs on the hot path BEFORE the provider call, and the same
redacted copy is what traces/logs ever see — raw PII never leaves the
gateway and never lands in the trace store.

Hindi / Devanagari PII (bonus): detection runs on a length-preserving
normalised copy where Devanagari digits (०-९) become ASCII digits, so a
match span found in the normalised text maps 1:1 onto the original.
Coverage:
- Devanagari-digit phone / Aadhaar sequences (grouped or contiguous,
  with or without +९१ / ० prefixes) — via the same digit patterns.
- Hindi-labelled fields: फोन / मोबाइल / आधार / पैन / ईमेल / खाता
  followed by a PII-shaped value. The value must look like PII (digit
  count, PAN shape, or an @), so ordinary sentences like
  "मेरा फोन अच्छा है" are never touched.
- Hinglish labels: "mera mobile number hai ...", "aadhaar number:",
  "pan number is ...", "mera number ..." — again only when a PII-shaped
  value follows.
- Labelled bank-account numbers (खाता संख्या / account number + 9-18
  digits).
"""
import copy
import json
import re

import jsonschema

# Devanagari digits -> ASCII, one codepoint each (length-preserving).
_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

_DIGITS = r"[0-9]"  # patterns run on normalised text, so ASCII suffices

# Ordered by specificity; overlaps resolve to the earliest-listed pattern.
_PATTERNS = [
    ("AADHAAR", re.compile(r"(?<!\d)\d{4}[\s-]?\d{4}[\s-]?\d{4}(?!\d)")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("PHONE", re.compile(r"(?<!\d)(?:\+91[\s-]?|0)?[6-9]\d{9}(?!\d)")),
]

# A digit run that may be grouped with spaces/dashes, optionally +91/0.
_PHONE_VALUE = r"(?:\+?91[\s-]?|0)?[6-9](?:[\s-]?\d){9}(?!\d)"
_AADHAAR_VALUE = r"\d{4}(?:[\s-]?\d{4}){2}(?!\d)"
_PAN_VALUE = r"[A-Z]{5}\d{4}[A-Z]"
_EMAIL_VALUE = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
_ACCOUNT_VALUE = r"\d(?:[\s-]?\d){8,17}(?!\d)"

# Separator between a label and its value: punctuation, copulas, or space.
_SEP = r"(?:\s*(?:है|हैं|hai|is|:|-|=|–|—)\s*|\s+)"

# (label, label-regex, value-regex). Value regexes are anchored right
# after the label+separator, so only PII-shaped values are redacted.
_LABELLED = [
    ("AADHAAR",
     r"(?:आधार(?:\s*(?:कार्ड|नंबर|संख्या|नम्बर))?|aadhaar|aadhar|uidai)"
     r"(?:\s*(?:number|no\.?|num|card))?",
     _AADHAAR_VALUE),
    ("PAN",
     r"(?:पैन(?:\s*(?:कार्ड|नंबर|संख्या|नम्बर))?|pan)"
     r"(?:\s*(?:number|no\.?|num|card))?",
     _PAN_VALUE),
    ("EMAIL",
     r"(?:ईमेल|ई-मेल|मेल|e-?mail|email)(?:\s*(?:id|address|पता))?",
     _EMAIL_VALUE),
    ("PHONE",
     r"(?:फोन|मोबाइल|संपर्क|phone|mobile|cell)"
     r"(?:\s*(?:नंबर|नम्बर|संख्या|number|no\.?|num))?",
     _PHONE_VALUE),
    # Hinglish "mera number ..." — bare "number" only with a Hinglish
    # possessive/copula context, so "order number 1234567890" style text
    # is not swept up by this rule (the plain PHONE pattern may still
    # catch a genuine mobile).
    ("PHONE",
     r"(?:mera|meri|my)\s+(?:number|no\.?|num)",
     _PHONE_VALUE),
    ("ACCOUNT",
     r"(?:खाता(?:\s*(?:संख्या|नंबर|नम्बर))?|बैंक\s*खाता|account)"
     r"(?:\s*(?:number|no\.?|num))?",
     _ACCOUNT_VALUE),
]

_LABELLED_PATTERNS = [
    (label, re.compile(rf"(?:{lab}){_SEP}(?P<value>{val})", re.IGNORECASE))
    for label, lab, val in _LABELLED
]


def _normalise(text: str) -> str:
    return text.translate(_DEVANAGARI_DIGITS)


def redact_text(text: str) -> str:
    if not text:
        return text
    norm = _normalise(text)
    spans: list[tuple[int, int, int, str]] = []  # start, end, priority, label
    for prio, (label, pat) in enumerate(_PATTERNS):
        for m in pat.finditer(norm):
            spans.append((m.start(), m.end(), prio, label))
    for i, (label, pat) in enumerate(_LABELLED_PATTERNS):
        for m in pat.finditer(norm):
            # Redact only the value, keep the label readable. Labelled
            # matches win ties over generic patterns (a 12-digit खाता
            # number is an ACCOUNT, not an AADHAAR).
            spans.append((m.start("value"), m.end("value"), -10 + i, label))
    if not spans:
        return text
    # Resolve overlaps: earliest start wins; ties -> higher priority
    # (lower number), then longer span.
    spans.sort(key=lambda s: (s[0], s[2], -(s[1] - s[0])))
    out, pos = [], 0
    for start, end, _prio, label in spans:
        if start < pos:
            continue  # overlaps an already-emitted redaction
        out.append(text[pos:start])
        out.append(f"[REDACTED:{label}]")
        pos = end
    out.append(text[pos:])
    return "".join(out)


def redact_messages(messages: list) -> list:
    """Deep-copy messages with all string content redacted."""
    msgs = copy.deepcopy(messages)
    for m in msgs:
        c = m.get("content")
        if isinstance(c, str):
            m["content"] = redact_text(c)
        elif isinstance(c, list):
            for part in c:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    part["text"] = redact_text(part["text"])
    return msgs


def check_blocked_topics(messages: list, blocked_topics: list) -> str | None:
    """Return the matched topic, or None. Case-insensitive substring match
    over user-role content."""
    if not blocked_topics:
        return None
    haystack = " ".join(
        m.get("content", "") for m in messages
        if m.get("role") == "user" and isinstance(m.get("content"), str)
    ).lower()
    for topic in blocked_topics:
        if topic and topic.lower() in haystack:
            return topic
    return None


def validate_json_schema(content: str | None, response_format: dict | None):
    """Return (ok, parsed_or_error). Only applies when the caller asked for
    response_format.type == 'json_schema'."""
    if not response_format or response_format.get("type") != "json_schema":
        return True, None
    schema = (response_format.get("json_schema") or {}).get("schema") or {}
    try:
        parsed = json.loads(content or "")
    except (json.JSONDecodeError, TypeError) as e:
        return False, f"output is not valid JSON: {e}"
    try:
        jsonschema.validate(parsed, schema)
    except jsonschema.ValidationError as e:
        return False, f"schema violation: {e.message}"
    return True, parsed


def repair_messages(messages: list, bad_output: str, error: str, response_format: dict) -> list:
    """Build the single automatic repair retry: same conversation plus a
    corrective instruction carrying the schema and the validation error."""
    schema = (response_format.get("json_schema") or {}).get("schema") or {}
    msgs = copy.deepcopy(messages)
    msgs.append({"role": "assistant", "content": bad_output or ""})
    msgs.append({
        "role": "user",
        "content": (
            "Your previous reply failed validation: " + error + ". "
            "Reply again with ONLY a JSON object matching this schema: "
            + json.dumps(schema)
        ),
    })
    return msgs
