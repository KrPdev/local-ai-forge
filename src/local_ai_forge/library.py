"""Model Lab: where base models come from, and the proof that they did not change since."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import fsio
from .errors import ForgeError
from .models import architecture, catalog, inspect
from .preflight import estimate, recipes

if TYPE_CHECKING:
    from .environments import Environments
    from .jobs.supervisor import Supervisor
    from .workspace import Workspace

HUB = "https://huggingface.co"
TOY = "simulation-base"
EVIDENCE = {"simulation": "simulation", "micro": "micro", "catalog": "real", "local": "local"}  # where a model comes from decides what a result proves
PUBLISHED = frozenset({"real", "local"})  # language models with a general knowledge that a training can damage


def evidence(model: dict[str, Any] | None) -> str | None:
    return EVIDENCE[model["kind"]] if model else None


class ModelLibrary:
    def __init__(self, space: Workspace, jobs: Supervisor, envs: Environments):
        self.space, self.store, self.jobs, self.envs = space, space.store, jobs, envs
        jobs.finishers |= {"fetch_model": self._fetched, "make_micro": self._micro_made}

    # --- looking ---------------------------------------------------------------------------

    def view(self, model: dict[str, Any]) -> dict[str, Any]:
        info = model["info"]
        keys = ("family", "parameters", "by_type", "weight_bytes", "license", "chat_template_sha256", "repo", "revision", "problems")
        return {
            **{k: model[k] for k in ("id", "name", "kind", "fingerprint", "created_at")},
            **{k: info.get(k) for k in keys},
            "evidence": evidence(model),
            "path": fsio.shown(model["path"]),
            "present": (Path(model["path"]) / "config.json").is_file(),
            "files": len(info.get("files", [])),
        }

    def listing(self) -> list[dict[str, Any]]:
        return [self.view(m) for m in self.store.list_models()]

    def catalog(self) -> dict[str, Any]:
        """What each model would cost, before any download."""
        device = self.envs.best()["device"]
        ready = {(m["info"].get("repo"), m["info"].get("revision")): m["id"] for m in self.store.list_models() if (Path(m["path"]) / "config.json").is_file()}
        found = []
        for entry in catalog.entries():
            shape = architecture.parse(entry["config"])
            needs = {}
            for method in ("lora", "qlora"):
                need = estimate.memory(shape, {**recipes.profile("conservative"), "method": method}, "cuda")
                needs[method] = {k: need["accelerator"][k] for k in ("low", "expected", "high")}
            kept = ("slug", "repo", "revision", "url", "license", "license_url", "parameters", "download_bytes")
            support = architecture.FAMILIES.get(shape.family, "unsupported")
            found.append({**{k: entry[k] for k in kept}, "needs": needs, "support": support, "model_id": ready.get((entry["repo"], entry["revision"]))})
        return {"checked_on": catalog.checked_on(), "models": found, "device": device}

    def intact(self, model: dict[str, Any]) -> None:
        """Read every byte again and compare with the registered fingerprints."""
        inspect.intact(Path(model["path"]), model["info"])

    def reference(self, model: dict[str, Any]) -> dict[str, Any]:
        """What a job needs to know about its base model."""
        info = model["info"]
        public = {k: info.get(k) for k in ("repo", "revision", "license")}
        files = {k: info.get(k, []) for k in ("files", "others")}  # the worker checks them again just before loading
        return {**{k: model[k] for k in ("id", "name", "kind", "path", "fingerprint")}, **public, "manifest": files}

    # --- adding ------------------------------------------------------------------------------

    def simulation(self) -> dict[str, Any]:
        """The toy base: the same bytes on every computer."""
        from .worker import simulation

        path = self.space.path("models", TOY)
        existing = next((m for m in self.store.list_models() if m["path"] == str(path)), None)
        if not (path / "config.json").is_file() or (existing and fsio.verify_tree(path, existing["info"]["files"])):
            simulation.create_model(path)  # our two files, written again identical; anything else in the folder stays
        if existing:
            return existing
        files = fsio.tree_manifest(path)
        info = {
            "config": fsio.read_json(path / "config.json"),
            "family": "forge-simulation",
            "parameters": simulation.FEATURES * simulation.CLASSES,
            "by_type": {"F32": simulation.FEATURES * simulation.CLASSES},
            "weight_bytes": sum(f["size"] for f in files if f["path"].endswith(".safetensors")),
            "license": "mit",
            "files": files,
            "others": [],
            "problems": [],
        }
        fingerprint = fsio.digest([[f["path"], f["size"], f["sha256"]] for f in files])
        return self.store.save_model("Simulation toy", "simulation", str(path), fingerprint, info)

    def look(self, path: str) -> dict[str, Any]:
        """Inspect a local folder without registering it."""
        folder = Path(path.strip().strip('"')).expanduser()
        if not folder.is_absolute():
            raise ForgeError("not_a_model", "Give the full path of the folder.")
        info = inspect.folder(folder)
        return {"path": str(folder), "name": folder.name, "info": info}

    def add_local(self, path: str, name: str | None = None) -> dict[str, Any]:
        """Register a folder where it is. It is only ever read."""
        found = self.look(path)
        if blocking := [p for p in found["info"]["problems"] if p["severity"] == "error"]:
            raise ForgeError("model_not_usable", blocking[0]["message"], "Choose another model folder.", details=found["info"]["problems"])
        return self.store.save_model((name or found["name"])[:120], "local", found["path"], found["info"]["fingerprint"], found["info"])

    def download(self, slug: str, accept_bytes: int | None) -> dict[str, Any]:
        """Start a verified download. The caller must repeat the exact size that was announced."""
        entry = catalog.get(slug)
        if accept_bytes != entry["download_bytes"]:
            raise ForgeError(
                "consent_needed",
                f"This downloads {entry['download_bytes'] / 1e9:.2f} GB from huggingface.co.",
                "Confirm that size to start.",
                details={"download_bytes": entry["download_bytes"], "license": entry["license"], "url": entry["url"]},
            )
        spec = {k: entry[k] for k in ("slug", "repo", "revision", "files", "license")}
        return self.jobs.submit("fetch_model", None, {**spec, "hub": HUB, "folder": f"{slug}-{entry['revision'][:8]}"})

    def _fetched(self, job: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
        spec, path = job["spec"], self.space.path("models", result["folder"])
        info = {**inspect.folder(path), **{k: spec[k] for k in ("repo", "revision", "license") if k in spec}}
        model = self.store.save_model(spec["repo"].split("/")[-1], "catalog", str(path), info["fingerprint"], info)
        return {**{k: v for k, v in result.items() if k != "model"}, "model_id": model["id"]}

    def micro(self, dataset: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
        """Make the tiny network that exercises the real libraries without a download."""
        environment = self.envs.best()
        self.envs.python(environment["name"])
        spec = {"backend": "transformers", "environment": environment["name"], "seed": 20261224, "steps": 250, "dataset": dataset["fingerprint"]}
        return self.jobs.submit("make_micro", None, spec, inputs={"train": rows})

    def _micro_made(self, job: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
        path = self.space.path("models", f"micro-{job['id'].rsplit('-', 1)[-1]}")
        shutil.rmtree(path, ignore_errors=True)  # left by a crash in the middle of this very function
        shutil.copytree(self.jobs.folder(job["id"]) / "model", path)
        info = inspect.folder(path)
        model = self.store.save_model("Micro model", "micro", str(path), info["fingerprint"], info)
        return {**result, "model_id": model["id"]}
