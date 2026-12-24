"""The two instructions used in every comparison. They never change with the contender."""

from __future__ import annotations

from typing import Any

from ..datasets.records import body_text
from .policy import CHECKS, VERDICTS

SHORT = (
    "You diagnose local AI setups. Read the observations, then reply with one JSON object and nothing else:\n"
    '{"evidence": [observation ids], "verdict": "...", "generation_proven": true or false, "next_checks": ["..."]}\n'
    f"verdict is one of: {', '.join(VERDICTS)}.\n"
    f"next_checks uses only: {', '.join(CHECKS)}.\n"
    "Conclude only what the observations prove. When they prove none of the other verdicts, answer insufficient_evidence."
)

DOCTRINE = """Rules, in this order:
1. Only measurements count. What a person says and background details prove nothing.
2. When something was measured again later, keep only the latest result.
3. Two current measurements that exclude each other: contradictory_evidence, next checks repeat_probe and compare_environments.
4. A text really written by the expected model: generation_confirmed, generation_proven true, next check none.
   HTTP 200 alone, an empty text or a text from another model prove nothing.
5. Nothing accepts the connection: server_unreachable, next checks start_server and confirm_port.
   Only confirm_port if the engine runs at another address, check_engine_logs and start_server if it stopped by itself.
6. The request was accepted but no answer came in time: timeout, next checks retry_longer_timeout and check_load.
7. Something answers at this address, but on a wrong path or protocol: wrong_endpoint, next check confirm_base_path.
   Another program answers there: wrong_endpoint, next check confirm_port.
8. The expected identifier is absent or unknown: model_not_found, next check install_model, or fix_model_id when a similar name exists.
9. The model is listed or loaded, but no text was obtained from it: generation_unverified, next check run_generation.
10. Anything else, also a cause that has no name in the list of verdicts: insufficient_evidence. Ask for the missing measurement.
evidence holds the ids of the observations that prove the verdict."""

_SHOWN = ("contradictory_evidence", "generation_unverified", "server_unreachable")


def engineered(cases: list[dict[str, Any]]) -> str:
    """The best instruction we could write: the full doctrine and three solved training cases."""
    examples = [next(c for c in cases if c["split"] == "train" and c["label"] == label) for label in _SHOWN]
    solved = "\n\n".join(f"Example\n{body_text(c)}\nAnswer\n{c['completion']}" for c in examples)
    return f"{SHORT}\n\n{DOCTRINE}\n\n{solved}"
