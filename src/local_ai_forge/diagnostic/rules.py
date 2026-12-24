"""A baseline without any model: phrases that read each line, then the same doctrine.

Every phrase below was taken from a line of the training split, and a test checks that each one
matches such a line. Its author also wrote the other splits, so its score stays an optimistic view of what
a handful of rules can do. If an adapter does not beat it, a developer should ship the rules.
"""

from __future__ import annotations

import json
import re

from .policy import Fact, decide

# The first line that matches wins.
_PHRASES = {
    "listen:crashed": r"with (exit )?code 1\b",
    "listen:elsewhere": r"\bcontainer\b",
    "route:stranger": r"belongs to|the program behind port",
    "gen:missing": r"no model is called|model is unknown|model does not exist",
    "gen:error": r"HTTP 500",
    "gen:empty": r"empty text|text field is empty|no text at all|\b0 tokens",
    "gen:other": r"reply is signed|reply contains a sentence written by",
    "gen:timeout": r"expired|no first word|without a first word|gives up|did not reply|out of time|nothing came|abandoned",
    "list:empty": r"list of models is empty|zero entries|nothing in it",
    "route:wrong": r"\b404\b|html|rejects",
    "connect:refused": r"refuse[sd]|no program listening|port \d+ closed|reported closed|: closed$|no listener|no entry|nobody listening"
    r"|fails to connect|cannot open|is impossible|no tcp connection|cannot be established",
    "list:absent": r"does not (show|have) it|does not appear|is missing from|not among|neither is",
    "health:ok": r"home page|GET /,? |status page|health page|healthy",
    "connect:ok": r"connections? .*(opens|accepted|opened|took)|accepts (the |tcp )?connections?|opening the connection",
}
# These two only count when the line names the expected model.
_WRITTEN = r"complete answer signed|full sentence from|each part (is )?signed|readable text|replies: |whole answer|text received from|is complete"
_LISTED = (
    r"\bis listed|list includes|and shows|is shown by|included$|is in the body|is available|in the list of models|list of models shows|model list came back"
    r"|exists on the server|on the server the identifier|contains exactly|is returned by|is on the server|in the list returned|command line of .* shows"
)
_CLAIM = r"\buser\b|colleague|forum post"
_OLD = r"last week"
SOURCES = (*_PHRASES.values(), _WRITTEN, _LISTED, _CLAIM, _OLD)

_FACTS = [(fact, re.compile(phrases, re.I)) for fact, phrases in _PHRASES.items()]
_WRITTEN_RE, _LISTED_RE, _CLAIM_RE, _OLD_RE = (re.compile(p, re.I) for p in (_WRITTEN, _LISTED, _CLAIM, _OLD))
_TIME = re.compile(r"\b(\d\d:\d\d)\b")
_IDENTIFIER = re.compile(r"[a-z][\w.\-/]*\d[\w.\-]*(?::[\w.\-]+)?|[a-z][\w.\-]*:latest", re.I)


def _stem(identifier: str) -> str:
    return re.split(r"[:]|-(?:q\d|f16|instruct|qat|latest)", identifier.lower())[0]


def _read(line: str, model: str) -> str:
    if _CLAIM_RE.search(line):
        return "claim:x"
    if model in line and _WRITTEN_RE.search(line):
        return "gen:ok"
    for fact, phrases in _FACTS:
        if phrases.search(line):
            return fact
    names = [n for n in (found.rstrip(".") for found in _IDENTIFIER.findall(line)) if n.lower() != model.lower()]
    if any(_stem(n) == _stem(model) for n in names):
        return "list:similar"
    return "list:present" if model in line and _LISTED_RE.search(line) else "noise:x"


def answer(text: str) -> str:
    """Same input and same output format as a model."""
    head, _, body = text.partition("Observations:")
    model = (re.search(r"Expected model: (.+)", head) or ["", ""])[1].strip()
    lines = re.findall(r"^(o\d+)\. (.*)$", body, re.M)
    times = sorted({t for _, line in lines for t in _TIME.findall(line)})
    facts = []
    for identifier, line in lines:
        fact, stamp = _read(line, model), _TIME.search(line)
        old = _OLD_RE.search(line) or (stamp and len(times) > 1 and stamp[1] != times[-1])
        facts.append(Fact.parse(identifier, f"old.{fact}" if old else fact))
    return json.dumps(decide(facts).answer())
