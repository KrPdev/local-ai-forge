"""Write models/catalog.json from the pinned revisions below, using the publisher's own metadata.

Nothing in the catalog is typed by hand except the choice of models and the notes: sizes,
fingerprints, licence and architecture come from the model hub at that exact revision.

    py -3 tools/build_catalog.py
"""

from __future__ import annotations

import json
import urllib.request
from datetime import date
from pathlib import Path

HUB = "https://huggingface.co"
OUT = Path(__file__).resolve().parents[1] / "src/local_ai_forge/models/catalog.json"
WANTED = {
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "model.safetensors",
    "LICENSE",
    "README.md",
}
CHOICES = [
    ("HuggingFaceTB/SmolLM2-360M-Instruct", "a10cc1512eabd3dde888204e902eca88bddb4951", "smollm2-360m-instruct"),
    ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775", "qwen2.5-0.5b-instruct"),
    ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", "qwen2.5-1.5b-instruct"),
]


def get(url: str):
    with urllib.request.urlopen(url, timeout=40) as reply:
        return json.load(reply)


def entry(repo: str, revision: str, slug: str) -> dict:
    info = get(f"{HUB}/api/models/{repo}/revision/{revision}")
    assert info["sha"] == revision and not info["gated"]
    files = []
    for item in get(f"{HUB}/api/models/{repo}/tree/{revision}"):
        if item["path"] in WANTED and item["type"] == "file":
            digest = {"sha256": item["lfs"]["oid"]} if "lfs" in item else {"git_sha1": item["oid"]}
            files.append({"path": item["path"], "size": item["size"], **digest})
    config = get(f"{HUB}/{repo}/resolve/{revision}/config.json")
    return {
        "slug": slug,
        "repo": repo,
        "revision": revision,
        "url": f"{HUB}/{repo}/tree/{revision}",
        "license": info["cardData"]["license"],
        "license_url": f"{HUB}/{repo}/blob/{revision}/" + ("LICENSE" if any(f["path"] == "LICENSE" for f in files) else "README.md"),
        "parameters": info["safetensors"]["total"],
        "download_bytes": sum(f["size"] for f in files),
        "files": files,
        "config": config,
    }


def main() -> None:
    models = [entry(*choice) for choice in CHOICES]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"checked_on": date.today().isoformat(), "models": models}, indent=2) + "\n", encoding="utf-8", newline="\n")
    for m in models:
        size = f"{m['parameters'] / 1e6:7.1f} M  {m['download_bytes'] / 1e9:.2f} GB"
        print(f"{m['slug']:<24} {m['license']:<11} {size}  {len(m['files'])} files  {m['config']['model_type']}")


if __name__ == "__main__":
    main()
