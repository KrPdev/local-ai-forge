"""Turn the families into numbered cases, and the cases into a sealed dataset.

Choices come from SHA-256, not from a random generator, so the same source gives the same
bytes on every Python version. The result is shipped as a plain file that anyone can read;
a test checks that the generator still produces exactly that file.
"""

from __future__ import annotations

import hashlib
import json
from functools import cache
from pathlib import Path
from typing import Any

from .. import fsio
from ..datasets.build import Built, build
from ..datasets.records import EMPTY
from . import prompts
from .families import FAMILIES, OOD, Family
from .policy import VERDICTS, Fact, decide

NAME, VERSION, LICENSE = "Forge Diagnostic", "1.1.0", "CC-BY-4.0"
SEED = 20261224
ORDER = ("evidence", "verdict", "generation_proven", "next_checks")  # look first, conclude next
FILE = Path(__file__).parent / "data" / f"forge-diagnostic-{VERSION}.jsonl"
PER_VERDICT = {"train": 6, "validation": 1, "test": 3}
SOURCE = "Written for Local AI Forge. Synthetic: no real log, person or machine."

# engine -> (port, model identifiers in the style of that engine)
ENGINES = {
    "Ollama": (11434, ("qwen2.5:0.5b", "llama3.2:3b", "gemma3:4b", "mistral:7b", "phi4-mini:3.8b")),
    "LM Studio": (1234, ("qwen2.5-7b-instruct", "llama-3.1-8b-instruct", "gemma-3-4b-it", "ministral-8b-instruct")),
    "llama.cpp": (8080, ("mistral-7b-q4_k_m.gguf", "qwen2.5-1.5b-q8_0.gguf", "smollm2-360m-f16.gguf", "gemma-3-1b-q6_k.gguf")),
}
OOD_ENGINES = {
    "vLLM": (8000, ("team/support-7b", "team/coder-3b", "team/base-1b")),
    "LocalAI": (8081, ("hermes-small", "phi-mini-local", "bert-chat")),
    "KoboldCpp": (5001, ("story-7b.q5", "story-13b.q4", "helper-3b.q8")),
    "Jan": (1337, ("tiny-assistant", "desk-assistant", "code-assistant")),
}
NOISE = (
    "Graphics memory in use: {gb} GB",
    "The computer was restarted {few} hours ago",
    "Drive C has {ram} GB free",
    "The system is Windows 11",
    "The antivirus is up to date",
    "The editor extension is in version {version}",
    "{engine} was installed {few} weeks ago",
    "The context length is set to {tokens}",
    "The temperature setting is 0.{few}",
    "The project folder holds {percent} files",
    "Memory in use: {percent} %",
    "The network cable is unplugged, the tests are local",
    "A browser is open with {few} tabs",
    "The screen language is French",
    "The settings file was edited {percent} minutes ago",
    "The graphics driver was updated this month",
)
CLAIMS = (
    "The user says that everything worked yesterday",
    "The user is sure that the server is running",
    "According to the user, the model is installed",
    "A colleague suspects the graphics card",
    "The user believes that the address is correct",
    "The user finds the computer slow today",
    "The user says that nothing was changed",
    "The user suspects the antivirus",
    "A forum post recommends reinstalling everything",
    "The user says that the model never answers",
)


def _number(*parts: Any) -> int:
    return int.from_bytes(hashlib.sha256("\x1f".join(map(str, (SEED, *parts))).encode()).digest()[:6], "big")


def _pick(options, *parts: Any):
    return options[_number(*parts) % len(options)]


def _similar(model: str) -> str:
    """Another identifier that a tired reader would take for the same one."""
    if ":" in model:
        return f"{model.split(':')[0]}:latest"
    if model.endswith(".gguf"):
        return model.replace("q4_k_m", "q5_k_m").replace("q8_0", "q4_0").replace("f16", "q8_0").replace("q6_k", "q5_k")
    return model.replace("-instruct", "-instruct-1m") if model.endswith("-instruct") else f"{model}-qat"


def _slots(family: Family, variant: int, engines: dict) -> dict[str, Any]:
    key = family.key
    engine = _pick(sorted(family.engines or engines), key, "engine", variant)
    port, models = engines[engine]
    start = _number(key, "model", variant)
    model, other, other2 = (models[(start + i) % len(models)] for i in range(3))
    hour = 8 + _number(key, "hour", variant) % 9
    minute = 10 + _number(key, "minute", variant) % 40
    return {
        "engine": engine,
        "port": port,
        "base": f"http://127.0.0.1:{port}/v1",
        "model": model,
        "other": other,
        "other2": other2,
        "similar": _similar(model),
        "other_port": port + 1 + _number(key, "port", variant) % 7,
        "ms": 3 + _number(key, "ms", variant) % 60,
        "s": (30, 45, 60, 90, 120)[_number(key, "s", variant) % 5],
        "few": 2 + _number(key, "few", variant) % 7,
        "gb": 2 + _number(key, "gb", variant) % 7,
        "ram": (8, 16, 24, 32)[_number(key, "ram", variant) % 4],
        "tokens": (512, 1024, 2048, 3000, 4096)[_number(key, "tokens", variant) % 5],
        "percent": 11 + _number(key, "percent", variant) % 80,
        "version": f"{1 + _number(key, 'v1', variant) % 4}.{_number(key, 'v2', variant) % 20}",
        "t1": f"{hour:02d}:{minute:02d}",
        "t2": f"{hour + 1:02d}:{minute:02d}",
    }


def _case(family: Family, variant: int, split: str) -> dict[str, Any]:
    slots = _slots(family, variant, OOD_ENGINES if split == "ood" else ENGINES)
    lines = [(line[0], line[1 + variant % (len(line) - 1)]) for line in family.lines]
    if family.extras:  # the number of lines says nothing about the verdict
        wanted = 2 + _number(family.key, "size", variant) % 3
        for n in range(wanted - len(lines)):
            kind, pool = _pick((("noise", NOISE), ("claim", CLAIMS)), family.key, "pool", variant, n)
            text = pool[(_number(family.key, "extra", variant) + n) % len(pool)]
            lines.insert(_number(family.key, "place", variant, n) % (len(lines) + 1), (f"{kind}:background", text))
    if not family.ordered:
        lines.sort(key=lambda line: _number(family.key, "order", variant, line[1]))
    lines = [(fact, text.format(**slots)) for fact, text in lines]

    decision = decide([Fact.parse(f"o{n}", fact) for n, (fact, _) in enumerate(lines, 1)])
    if decision.verdict != family.verdict:  # the author and the doctrine must agree
        raise ValueError(f"{family.key}: written for {family.verdict}, doctrine says {decision.verdict}")
    numbered = "\n".join(f"o{n}. {text}" for n, (_, text) in enumerate(lines, 1))
    return {
        "id": f"{family.key}-{variant + 1}",
        "group": family.key,
        "label": decision.verdict,
        "split": split,
        "text": f"Engine: {slots['engine']}\nTarget: {slots['base']}\nExpected model: {slots['model']}\nObservations:\n{numbered}",
        "answer": decision.answer(),
        "facts": [{"id": f"o{n}", "fact": fact} for n, (fact, _) in enumerate(lines, 1)],
        "engine": slots["engine"],
    }


def _kind(family: Family) -> tuple[str, ...]:
    """The measurements that decide a family, without their wording.

    A contradiction is a pair, so there are many of them. What has to be taught is the sort of conflict: a closed port
    that answers, two lists, two generations, or a generation against a list.
    """
    facts = [Fact.parse(f"o{n}", line[0]) for n, line in enumerate(family.lines, 1)]
    cited = set(decide(facts).evidence)
    if family.verdict == "contradictory_evidence":
        subjects = sorted({f.subject for f in facts if f.id in cited})
        return ("connect",) if "connect" in subjects else tuple(subjects)
    return tuple(sorted({f"{f.subject}:{f.value}" for f in facts if f.id in cited}))


def _share(families: list[Family]) -> dict[str, list[Family]]:
    """Draw the splits of one verdict so that no kind of proof is tested without being taught.

    Families keep the order given by their hash. Test, then validation, take one family from each kind in turn,
    and always leave at least one of that kind to the training.
    """
    kinds: dict[tuple[str, ...], list[Family]] = {}
    for family in sorted(families, key=lambda f: _number("split", f.key)):
        kinds.setdefault(_kind(family), []).append(family)
    order = sorted(kinds, key=lambda k: (-len(kinds[k]), k))
    made: dict[str, list[Family]] = {"train": [], "validation": [], "test": []}
    for name in ("test", "validation"):
        while len(made[name]) < PER_VERDICT[name]:
            before = len(made[name])
            for kind in order:
                if len(kinds[kind]) > 1 and len(made[name]) < PER_VERDICT[name]:
                    made[name].append(kinds[kind].pop(0))
            if len(made[name]) == before:
                raise ValueError("too many kinds with a single family")
    made["train"] = [f for kind in order for f in kinds[kind]]
    return made


def _raw() -> list[dict[str, Any]]:
    rows = []
    for verdict in VERDICTS:
        families = [f for f in FAMILIES if f.verdict == verdict]
        assert len(families) == sum(PER_VERDICT.values()), verdict
        rows += [_case(family, variant, split) for split, chosen in _share(families).items() for family in chosen for variant in range(3)]
    rows += [_case(family, variant, "ood") for family in OOD for variant in range(2)]
    return rows


def _record(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "group": row["group"],
        "label": row["label"],
        "split": row["split"],
        "prompt": [{"role": "system", "content": prompts.SHORT}, {"role": "user", "content": row["text"]}],
        "completion": json.dumps({key: row["answer"][key] for key in ORDER}),
        "meta": {"facts": row["facts"], "engine": row["engine"], "corpus": VERSION},
    }


def generate() -> list[dict[str, Any]]:
    return [_record(row) for row in _raw()]


def load() -> list[dict[str, Any]]:
    return [_record(row) for row in fsio.read_jsonl(FILE)]


@cache
def built() -> Built:
    """The corpus after the same checks as any imported file."""
    rows = [
        {
            "id": c["id"],
            "group": c["group"],
            "label": c["label"],
            "split": c["split"],
            "messages": [*c["prompt"], {"role": "assistant", "content": c["completion"]}],
        }
        for c in load()
    ]
    mapping = {**EMPTY, "kind": "messages", "messages": "messages", "id": "id", "group": "group", "label": "label"}
    result = build(rows, {"mapping": mapping, "split": {"field": "split"}, "details": {"source": SOURCE, "license": LICENSE, "note": ""}})
    meta = {c["id"]: c["meta"] for c in load()}
    return Built([{**r, "meta": meta[r["id"]]} for r in result.records], result.splits, result.report)


def install(studio) -> dict[str, Any]:
    """Add the corpus to a workspace. Calling it twice returns the same dataset."""
    origin = {"kind": "builtin", "builtin": "forge-diagnostic", "version": VERSION, "sha256": fsio.sha256_file(FILE)}
    return studio.install(f"{NAME} {VERSION}", built(), origin, {"source": SOURCE, "license": LICENSE})


if __name__ == "__main__":  # py -m local_ai_forge.diagnostic.corpus
    from . import scorer

    fsio.write_jsonl(FILE, _raw())
    fsio.write_json(FILE.with_name("diagnostic.schema.json"), scorer.schema())
    print(f"{len(_raw())} cases written to {FILE}")
