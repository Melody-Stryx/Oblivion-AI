"""Deterministic guards against storing credentials and sensitive identifiers.

The extraction prompt also tells the model not to return this material, but a
prompt is not a security boundary.  These checks therefore run again in the
learning layer and in ``OblivionCore.remember`` before anything is persisted
as a learned memory.

The aim is to block actual values and assignments (``password is hunter2``,
an API key, a card number) without blocking mere discussion of the topic
(``uses a password manager``, ``never share passwords``).
"""

from __future__ import annotations

import re


_LABEL = (
    r"(?:password|passwd|passcode|pwd|pin(?:\s*code)?|cvv|cvc|"
    r"api[\s_-]*key|access[\s_-]*token|auth(?:entication)?[\s_-]*token|"
    r"refresh[\s_-]*token|client[\s_-]*secret|secret[\s_-]*key|"
    r"private[\s_-]*key|recovery[\s_-]*code|seed[\s_-]*phrase|"
    r"mnemonic(?:\s+phrase)?|account[\s_-]*(?:number|no\.?|id)|"
    r"iban|ssn|social[\s_-]*security(?:[\s_-]*number)?|"
    r"passport[\s_-]*(?:number|no\.?)|"
    r"driver'?s?[\s_-]*licen[cs]e[\s_-]*(?:number|no\.?)|"
    r"card[\s_-]*(?:number|no\.?)|routing[\s_-]*number|sort[\s_-]*code)"
)

# Words that commonly follow a label without being a credential value.
_NON_VALUE = {
    "manager", "managers", "policy", "policies", "reset", "resets", "required",
    "requirement", "requirements", "never", "not", "no", "none", "unknown",
    "changed", "change", "changes", "expired", "expires", "expiry", "prompt",
    "field", "fields", "box", "screen", "page", "button", "link", "help",
    "recovery", "security", "protection", "protected", "hygiene", "strength",
    "length", "rule", "rules", "advice", "tip", "tips", "is", "are", "was",
    "were", "should", "must", "can", "cannot", "can't", "dont", "don't",
    "share", "shared", "sharing", "store", "stored", "storing", "use",
    "used", "using", "uses", "the", "a", "an", "my", "your", "their", "this",
    "that", "it", "them", "they", "with", "without", "for", "from", "in",
    "on", "at", "to", "of", "and", "or", "if", "when", "what", "where",
    "rotation", "management", "handling", "storage", "authentication",
    "access", "out", "safe", "secure", "hidden", "private", "personal",
    "important", "sensitive", "confidential", "vault", "keychain",
}

_ASSIGNMENT_RE = re.compile(
    r"\b" + _LABEL + r"\b\s*(?:is|are|was|were|:|=|-|—|–)?\s*"
    r"[\"'“”‘’]?(?P<value>[^\s\"'“”‘’,;]+)",
    re.IGNORECASE,
)

_TOKEN_PATTERNS = (
    re.compile(r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{12,}", re.IGNORECASE),
    re.compile(r"\b(?:sk|rk|pk)-(?:live|test|proj)?-?[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    # JWT-shaped values.
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
)

_SSN_RE = re.compile(r"\b(?P<area>\d{3})-(?P<group>\d{2})-(?P<serial>\d{4})\b")
_IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,3})?\b")
_CARD_CANDIDATE_RE = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")


def _luhn_ok(digits: str) -> bool:
    total = 0
    parity = len(digits) % 2
    for index, char in enumerate(digits):
        value = int(char)
        if index % 2 == parity:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def _iban_ok(candidate: str) -> bool:
    compact = re.sub(r"\s+", "", candidate).upper()
    if not 15 <= len(compact) <= 34:
        return False
    rearranged = compact[4:] + compact[:4]
    numeric = "".join(
        str(int(char, 36)) if char.isalpha() else char for char in rearranged
    )
    return int(numeric) % 97 == 1


def contains_sensitive_data(*texts: object) -> bool:
    """Return True if any text contains an actual credential/identifier value."""

    for raw in texts:
        if raw is None:
            continue
        text = " ".join(str(raw).split())
        if not text:
            continue
        if any(pattern.search(text) for pattern in _TOKEN_PATTERNS):
            return True
        for match in _ASSIGNMENT_RE.finditer(text):
            value = match.group("value").strip(").]}").casefold()
            # A label followed by a topic word is discussion, not a value:
            # "password manager", "password reset", "never share passwords".
            if value in _NON_VALUE:
                continue
            if len(value) >= 3:
                return True
        for match in _SSN_RE.finditer(text):
            area = int(match.group("area"))
            if area not in {0, 666} and area < 900 and match.group("group") != "00" \
                    and match.group("serial") != "0000":
                return True
        for match in _IBAN_RE.finditer(text.upper()):
            if _iban_ok(match.group(0)):
                return True
        for match in _CARD_CANDIDATE_RE.finditer(text):
            digits = re.sub(r"\D", "", match.group(0))
            if 13 <= len(digits) <= 19 and _luhn_ok(digits):
                return True
    return False


_QUESTION_START_RE = re.compile(
    r"^(?:what|when|where|who|whom|whose|why|how|which|can|could|would|"
    r"should|do|does|did|is|are|was|were|have|has|had)\b",
    re.IGNORECASE,
)
_HYPOTHETICAL_RE = re.compile(
    r"\b(?:hypothetically|hypothetical|imagine(?:\s+if)?|what\s+if|"
    r"suppose\s+(?:i|we|you)\b|pretend(?:ing)?\s+(?:i|we|you|to)\b|"
    r"role[\s-]?play(?:ing)?|in\s+a\s+fictional\s+scenario)\b",
    re.IGNORECASE,
)
_THIRD_PARTY_QUOTE_RE = re.compile(
    r"^\s*(?:[\"“].+[\"”]\s*[-—–]\s*\w+|"
    r"(?:he|she|they|someone|somebody|my\s+\w+|a\s+\w+|\w+)\s+"
    r"(?:said|says|told\s+me|wrote|texted|messaged)\s*[:\"“])",
    re.IGNORECASE | re.DOTALL,
)


def is_non_durable_memory(content: str, evidence: str) -> bool:
    """Reject transient questions, hypotheticals, and quoted third-party text.

    Deliberately narrow: a durable preference stated inside a conditional
    ("if I had to choose, I prefer tea") is not rejected merely for the
    conditional.  Explicit hypothetical/roleplay framing is.
    """

    clean_content = " ".join(str(content).split())
    clean_evidence = " ".join(str(evidence).split())
    if clean_content.endswith("?") or _QUESTION_START_RE.match(clean_content):
        return True
    if clean_evidence.endswith("?") and _QUESTION_START_RE.match(clean_evidence):
        return True
    if _HYPOTHETICAL_RE.search(clean_content) or _HYPOTHETICAL_RE.search(clean_evidence):
        return True
    if _THIRD_PARTY_QUOTE_RE.search(clean_evidence):
        return True
    if re.match(
        r"^(?:quoted|quote|third[\s-]?party)\b", clean_content, re.IGNORECASE
    ):
        return True
    return False
