"""The doctrine: from observed facts to the only conclusion they justify.

Labels are computed here, never typed by hand, so every expected answer can be traced
to a rule. A fact is written `subject:value`, with `old.` in front when a later
measurement of the same subject replaced it.

connect  refused | ok            does something accept the connection at the target address?
listen   elsewhere | crashed     the engine runs, but not at this address, or it stopped by itself
health   ok                      the server answers on its home or health page
route    wrong | stranger        something answers, but not on this path or protocol, or it is another program
list     present | absent | similar | empty   is the exact expected identifier available?
gen      ok | empty | other | missing | timeout | error   what did a generation request give?
auth     denied                  the server refuses the request for lack of a key
claim, noise                     statements and background: they prove nothing
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

VERDICTS = (
    "server_unreachable",
    "wrong_endpoint",
    "model_not_found",
    "timeout",
    "generation_unverified",
    "contradictory_evidence",
    "insufficient_evidence",
    "generation_confirmed",
)
CHECKS = (
    "start_server",
    "confirm_port",
    "confirm_base_path",
    "list_models",
    "fix_model_id",
    "install_model",
    "run_generation",
    "retry_longer_timeout",
    "check_engine_logs",
    "check_load",
    "repeat_probe",
    "compare_environments",
    "check_credentials",
    "none",
)
ABSTENTIONS = frozenset({"contradictory_evidence", "insufficient_evidence"})
VALUES = {
    "connect": ("refused", "ok"),
    "listen": ("elsewhere", "crashed"),
    "health": ("ok",),
    "route": ("wrong", "stranger"),
    "list": ("present", "absent", "similar", "empty"),
    "gen": ("ok", "empty", "other", "missing", "timeout", "error"),
    "auth": ("denied",),
}


@dataclass(frozen=True)
class Fact:
    id: str
    subject: str
    value: str
    current: bool = True

    @classmethod
    def parse(cls, identifier: str, text: str) -> Fact:
        old = text.startswith("old.")
        subject, _, value = text.removeprefix("old.").partition(":")
        if subject not in ("claim", "noise") and value not in VALUES.get(subject, ()):
            raise ValueError(f"unknown fact {text!r}")
        return cls(identifier, subject, value, not old)


@dataclass(frozen=True)
class Decision:
    verdict: str
    evidence: tuple[str, ...]
    checks: tuple[str, ...]  # the answer we teach
    accepted: frozenset[str]  # every check that a careful person could defend

    @property
    def proven(self) -> bool:
        return self.verdict == "generation_confirmed"

    def answer(self) -> dict[str, Any]:
        return {"evidence": list(self.evidence), "verdict": self.verdict, "generation_proven": self.proven, "next_checks": list(self.checks)}


def decide(facts: list[Fact]) -> Decision:
    measured = [f for f in facts if f.current and f.subject in VALUES]

    def ids(subject: str, *values: str) -> tuple[str, ...]:
        return tuple(f.id for f in measured if f.subject == subject and (not values or f.value in values))

    def result(verdict: str, evidence: tuple[str, ...], checks: tuple[str, ...], also: tuple[str, ...] = ()) -> Decision:
        return Decision(verdict, tuple(sorted(set(evidence), key=lambda i: int(i[1:]))), checks, frozenset(checks) | frozenset(also))

    # 1. Two current measurements that exclude each other: nobody can conclude.
    conflict: tuple[str, ...] = ()
    for subject in VALUES:
        if len({f.value for f in measured if f.subject == subject}) > 1:
            conflict += ids(subject)
    refused = ids("connect", "refused")
    answered = ids("health") + ids("route") + ids("list") + ids("gen")
    missing = ids("list", "absent", "similar", "empty")
    if refused and answered:
        conflict += refused + answered
    if ids("list", "present") and ids("gen", "missing"):
        conflict += ids("list", "present") + ids("gen", "missing")
    if missing and ids("gen", "ok"):
        conflict += missing + ids("gen", "ok")
    if conflict:
        return result("contradictory_evidence", conflict, ("repeat_probe", "compare_environments"), ("check_engine_logs",))

    # 2. Direct proof, then causes from the outside to the inside.
    if done := ids("gen", "ok"):
        return result("generation_confirmed", done, ("none",))
    if refused:
        checks = (
            ("confirm_port",)
            if ids("listen", "elsewhere")
            else ("check_engine_logs", "start_server")
            if ids("listen", "crashed")
            else ("start_server", "confirm_port")
        )
        return result("server_unreachable", refused + ids("listen"), checks, ("start_server", "confirm_port", "check_engine_logs"))
    if late := ids("gen", "timeout"):
        return result("timeout", late, ("retry_longer_timeout", "check_load"), ("check_engine_logs",))
    if wrong := ids("route"):
        checks = ("confirm_port",) if ids("route", "stranger") else ("confirm_base_path",)
        return result("wrong_endpoint", wrong, checks, ("confirm_base_path", "confirm_port", "list_models"))
    unknown = ids("gen", "missing")
    if missing or unknown:
        close = ids("list", "similar")
        checks = ("fix_model_id",) if close else ("list_models",) if unknown and not missing else ("install_model",)
        return result("model_not_found", missing + unknown, checks, ("fix_model_id", "install_model", "list_models"))
    if seen := ids("list", "present") + ids("gen", "empty", "other"):
        checks = ("list_models", "run_generation") if ids("gen", "other") else ("run_generation",)
        return result("generation_unverified", seen, checks, ("check_engine_logs",) if ids("gen") else ())

    # 3. Nothing above is proven: say so, and ask for the measurement that is missing.
    if denied := ids("auth", "denied"):
        return result("insufficient_evidence", denied, ("check_credentials",))
    if broken := ids("gen", "error"):
        return result("insufficient_evidence", broken, ("check_engine_logs",), ("check_load", "run_generation", "repeat_probe"))
    if reachable := ids("health") + ids("connect", "ok"):
        return result("insufficient_evidence", reachable, ("list_models", "run_generation"))
    return result("insufficient_evidence", (), ("list_models", "run_generation"), ("repeat_probe", "confirm_port", "check_engine_logs"))
