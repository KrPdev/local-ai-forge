"""Everything the application can do. The command line and the local server call this class and nothing else."""

from __future__ import annotations

import math
import os
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import __version__, fsio, stages
from .arena import contract as contracts
from .arena import report as reports
from .diagnostic import corpus, general, prompts
from .environments import Environments
from .errors import ForgeError
from .exports import Exports
from .ids import now
from .jobs import checkpoints, state
from .jobs.supervisor import Supervisor
from .library import PUBLISHED, ModelLibrary, evidence
from .preflight import check, probe, recipes
from .workspace import Workspace

SETTINGS = frozenset({"dataset_id", "model_id", "profile", "recipe", "contract", "device"})
DEVICES = ("auto", "cpu", "cuda")
_EMPTY: dict[str, Any] = {"dataset_id": None, "model_id": None, "profile": "conservative", "recipe": None, "contract": None, "device": "auto"}
# Used for the reload proof of adapters trained on private data: no example of the user ends up in an export.
_NEUTRAL = ("Introduce yourself in one sentence.", "Name three colours.", "What is a file?")
_WAIT = 24 * 3600


def _refuse(code: str, message: str, hint: str = "", **options: Any) -> ForgeError:
    return ForgeError(code, message, hint, **options)


class Forge:
    def __init__(self, home: Path | str | None = None, *, grace_seconds: float = 120):
        self.space = Workspace(home)
        self.store = self.space.store
        self.envs = Environments(self.space)
        self.jobs = Supervisor(self.space, grace_seconds=grace_seconds, python_for=self._python_for)
        self._uploads = threading.Lock()
        self.models = ModelLibrary(self.space, self.jobs, self.envs)
        self._exports = Exports(self.space, self.jobs, self.models, self.envs)
        self.jobs.finishers |= {"train": self._trained, "evaluate": self._evaluated}

    def close(self) -> None:
        self.jobs.close()

    def _python_for(self, job: dict[str, Any]) -> str:
        import sys

        name = job["spec"].get("environment")
        return str(self.envs.python(name)) if name else sys.executable

    # --- the workshop ----------------------------------------------------------------------------

    def machine(self) -> dict[str, Any]:
        return probe.machine(self.space.home)

    def overview(self) -> dict[str, Any]:
        active = self.store.list_jobs(states=frozenset(state.STATES) - state.TERMINAL)
        return {
            "version": __version__,
            "home": fsio.shown(self.space.home),
            "projects": [self._card(p) for p in self.store.list_projects()],
            "active": [self.brief(j) for j in active],
            "environments": self.envs.listing(),
            "counts": {"datasets": len(self.store.list_datasets()), "models": len(self.store.list_models())},
        }

    # --- projects -----------------------------------------------------------------------------------

    def create_project(self, name: str, goal: str = "", config: dict[str, Any] | None = None) -> dict[str, Any]:
        project = self.store.create_project(self._name(name), goal.strip()[:2000], "sft", {**_EMPTY, "recipe": recipes.profile("conservative")})
        return self.configure(project["id"], config) if config else self.project(project["id"])

    @staticmethod
    def _name(name: Any) -> str:
        if not isinstance(name, str) or not name.strip():
            raise _refuse("name_needed", "Give the project a name.")
        return name.strip()[:120]

    def rename(self, identifier: str, name: str, goal: str | None = None, revision: int | None = None) -> dict[str, Any]:
        changes = {"name": self._name(name)} | ({} if goal is None else {"goal": goal.strip()[:2000]})
        self.store.update_project(identifier, changes, revision)
        return self.project(identifier)

    def duplicate(self, identifier: str, name: str | None = None) -> dict[str, Any]:
        """Same settings, no experiments."""
        return self.project(self.store.duplicate_project(identifier, name)["id"])

    def configure(self, identifier: str, changes: dict[str, Any], revision: int | None = None) -> dict[str, Any]:
        """Change settings. Everything is checked before anything is saved."""
        if not isinstance(changes, dict) or (unknown := set(changes) - SETTINGS):
            raise _refuse("invalid_setting", f"Unknown setting: {', '.join(sorted(unknown)) if isinstance(changes, dict) else 'not an object'}.")
        project = self.store.get_project(identifier)
        old = {**_EMPTY, **project["config"]}
        config = {**old, **{k: changes[k] for k in ("dataset_id", "model_id", "device") if k in changes}}
        if config["device"] not in DEVICES:
            raise _refuse("invalid_setting", "The device must be auto, cpu or cuda.")
        dataset, model = self._chosen(config)
        before = self._default_contract(*self._chosen(old))
        toy, was_toy = evidence(model) == "simulation", evidence(self._chosen(old)[1]) == "simulation"

        if toy:
            config["profile"], config["recipe"] = "simulation", old["recipe"] if was_toy else dict(recipes.SIMULATION)
        elif was_toy or config["recipe"] is None:
            config["profile"], config["recipe"] = "conservative", recipes.profile("conservative")
        if "profile" in changes and not toy and changes["profile"] != "custom":
            config["recipe"] = recipes.profile(changes["profile"])
        if "recipe" in changes:
            config["recipe"] = recipes.validate_simulation(changes["recipe"]) if toy else recipes.validate(changes["recipe"])
        if not toy:
            config["profile"] = next((n for n in recipes.PROFILES if recipes.profile(n) == config["recipe"]), "custom")

        default = self._default_contract(dataset, model)
        if config["contract"] is None or default != before:
            config["contract"] = default
        if "contract" in changes:
            config["contract"] = contracts.validate({**(default or {}), **changes["contract"]}) if isinstance(changes["contract"], dict) else None
        self.store.update_project(identifier, {"config": config}, revision)
        return self.project(identifier)

    def _chosen(self, config: dict[str, Any]) -> tuple[dict | None, dict | None]:
        dataset = self.store.get_dataset(config["dataset_id"]) if config.get("dataset_id") else None
        model = self.store.get_model(config["model_id"]) if config.get("model_id") else None
        return dataset, model

    @staticmethod
    def _default_contract(dataset: dict | None, model: dict | None) -> dict[str, Any] | None:
        """Criteria that this pair can really be measured on."""
        if not dataset or not model:
            return None
        level = evidence(model)
        short = (dataset["info"]["report"] or {}).get("short_answers", 0) >= 0.8
        return contracts.default(reports.scorer_for(dataset).NAME, retention=level in PUBLISHED, prompt=level != "simulation", exact=short)

    @staticmethod
    def _inputs(dataset: dict | None, model: dict | None, config: dict[str, Any]) -> str | None:
        """Fingerprint of everything that decides a result."""
        if not dataset or dataset["status"] != "sealed" or not model:
            return None
        facts = {"dataset": dataset["fingerprint"], "model": model["fingerprint"], "contract": contracts.fingerprint(config["contract"])}
        return fsio.digest({**facts, "recipe": config["recipe"], "device": config["device"]})

    def project(self, identifier: str) -> dict[str, Any]:
        project = self.store.get_project(identifier)
        config = {**_EMPTY, **project["config"]}
        dataset, model = self._chosen(config)
        inputs, found = self._inputs(dataset, model, config), self.store.get_check(identifier)
        jobs = self.store.list_jobs(project_id=identifier)
        made = [e for e in self._exports.listing() if e["project_id"] == identifier]
        steps = stages.compute(project, dataset, model, inputs, found, jobs, made)
        return {
            **{k: project[k] for k in ("id", "name", "goal", "revision", "created_at", "updated_at")},
            "config": config,
            "inputs": inputs,
            "evidence": evidence(model),
            "dataset": self.dataset_card(dataset) if dataset else None,
            "model": self.models.view(model) if model else None,
            "default_contract": self._default_contract(dataset, model),
            "preflight": {**found["result"], "current": found["inputs"] == inputs} if found else None,
            "stages": steps,
            "next": stages.following(steps),
        }

    def _card(self, project: dict[str, Any]) -> dict[str, Any]:
        full = self.project(project["id"])
        verdict = next((s.get("verdict") for s in full["stages"] if s["key"] == "evaluation"), None)
        kept = ("id", "name", "goal", "created_at", "updated_at", "stages", "next", "evidence")
        names = {k: full[k]["name"] if full[k] else None for k in ("dataset", "model")}
        return {**{k: full[k] for k in kept}, **names, "verdict": verdict}

    def history(self, identifier: str) -> list[dict[str, Any]]:
        """Every experiment of a project, most recent first."""
        self.store.get_project(identifier)
        return [self.brief(j) for j in reversed(self.store.list_jobs(project_id=identifier))]

    # --- deleting ----------------------------------------------------------------------------------------

    def delete(self, kind: str, identifier: str, accept: str | None = None, *, sure: bool = False) -> str:
        """Erase something and all its files. `accept` is the plan that the person has read: nothing else goes with it.

        `sure` is for what the application itself has just made, such as the draft of an import that failed.
        """
        name, jobs, paths = getattr(self, f"_doomed_{kind}")(identifier)
        if any(j["state"] not in state.TERMINAL for j in jobs):
            raise _refuse("job_active", "A job is still using it.", "Stop the job first.", status=409)
        paths = [*paths, *(self.jobs.folder(j["id"]) for j in jobs)]
        plan = fsio.digest([identifier, sorted(j["id"] for j in jobs), sorted(p.name for p in paths)])
        if accept != plan and not sure:  # also when something was added since the person read the list
            size = sum(f.stat().st_size for p in paths for f in ([p] if p.is_file() else p.rglob("*")) if f.is_file())
            told = f"This erases the {kind} {name!r}, {len(jobs)} job(s) and {size / 1e6:.1f} MB of files. It cannot be undone."
            raise _refuse("confirm_delete", told, status=409, details={"accept": plan, "name": name, "jobs": len(jobs), "bytes": size})

        def forget() -> None:
            before = self._past_uses()
            if kind == "project":
                self._remember_uses(jobs)
            try:
                self.store.forget(kind, identifier, [j["id"] for j in jobs])
            except BaseException:
                self._save_uses(before)
                raise

        self.space.erase(paths, forget)
        if kind == "project":
            self._exports.release(identifier)
        return identifier

    def _doomed_project(self, identifier: str) -> tuple[str, list[dict], list[Path]]:
        project = self.store.get_project(identifier)
        unverified = [e["id"] for e in self._exports.listing() if e["project_id"] == identifier and not e.get("verified_at")]
        return project["name"], self.store.list_jobs(project_id=identifier), [p for e in unverified for p in self._exports.paths(e)]

    def _doomed_export(self, identifier: str) -> tuple[str, list[dict], list[Path]]:
        jobs = self.store.list_jobs(kind="verify")
        busy = [j for j in jobs if j["spec"]["export_id"] == identifier and (j["project_id"] is None or j["state"] not in state.TERMINAL)]
        return self._exports.info(identifier)["name"], busy, self._exports.paths(identifier)

    def _doomed_dataset(self, identifier: str) -> tuple[str, list[dict], list[Path]]:
        dataset = self.store.get_dataset(identifier)
        return dataset["name"], self._alone("dataset", identifier), [self.space.path("datasets", identifier)]

    def _doomed_model(self, identifier: str) -> tuple[str, list[dict], list[Path]]:
        model = self.store.get_model(identifier)
        path = Path(model["path"])
        same = [m for m in self.store.list_models() if os.path.normcase(m["path"]) == os.path.normcase(path)]
        # A folder of the user is forgotten, never erased. Ours is found again from its name, which refuses a link put in its place.
        mine = path.parent == self.space.home / "models" and model["kind"] != "local" and len(same) == 1
        return model["name"], self._alone("model", identifier), [self.space.path("models", path.name)] if mine else []

    def _alone(self, kind: str, identifier: str) -> list[dict]:
        """The jobs that go with a dataset or a model, or an error if a project still needs it."""
        jobs = [j for j in self.store.list_jobs() if isinstance(j["spec"].get(kind), dict) and j["spec"][kind].get("id") == identifier]
        seal = self.store.get_dataset(identifier)["fingerprint"] if kind == "dataset" else None
        if seal and sum(d["fingerprint"] == seal for d in self.store.list_datasets()) == 1:  # a micro model was made from a copy of its rows
            jobs += [j for j in self.store.list_jobs(kind="make_micro") if j["spec"]["dataset"] == seal]
        projects = {p["id"]: p for p in self.store.list_projects()}
        users = {p["name"] for p in projects.values() if p["config"].get(f"{kind}_id") == identifier}
        users |= {projects[j["project_id"]]["name"] for j in jobs if j["project_id"] in projects}
        if users:
            raise _refuse("still_used", f"This {kind} is used by: {', '.join(sorted(users))}.", "Delete these projects first.", status=409)
        return jobs

    # --- datasets --------------------------------------------------------------------------------------

    @staticmethod
    def dataset_card(dataset: dict[str, Any]) -> dict[str, Any]:
        info, report = dataset["info"], dataset["info"]["report"] or {}
        return {
            **{k: dataset[k] for k in ("id", "name", "status", "fingerprint", "created_at")},
            "origin": info["origin"],
            "details": info["decisions"]["details"],
            "records": report.get("records"),
            "splits": report.get("splits"),
            "blocking": report.get("blocking"),
            "diagnostic": reports.is_diagnostic(dataset),
        }

    def datasets(self) -> list[dict[str, Any]]:
        return [self.dataset_card(d) for d in self.store.list_datasets()]

    def add_diagnostic(self) -> dict[str, Any]:
        return corpus.install(self.space.studio)

    def make_micro(self, dataset_id: str) -> dict[str, Any]:
        """The micro model learns the format of the answers from the training split, never which answer is right."""
        dataset = self.store.get_dataset(dataset_id)
        return self.models.micro(dataset, self.space.studio.load(dataset_id, "train"))

    # --- preflight -----------------------------------------------------------------------------------------

    def _environment(self, device: str) -> dict[str, Any]:
        return self.envs.best() if device == "auto" else self.envs.describe(device)

    def _judge(self, dataset: dict | None, model: dict | None, recipe: dict[str, Any], device: str) -> dict[str, Any]:
        machine = self.machine()
        if evidence(model) == "simulation":
            return check.simulation(machine, dataset)
        return check.judge(machine, self._environment(device), model, dataset, recipe)

    def _snapshot(self, identifier: str) -> dict[str, Any]:
        """Everything an operation depends on, read once: a change made meanwhile in another tab cannot slip in."""
        config = {**_EMPTY, **self.store.get_project(identifier)["config"]}
        dataset, model = self._chosen(config)
        return {"project_id": identifier, "config": config, "dataset": dataset, "model": model, "inputs": self._inputs(dataset, model, config)}

    def preflight(self, identifier: str) -> dict[str, Any]:
        """Measure now and compare with the need. Downloads nothing, loads nothing."""
        return self._measure(self._snapshot(identifier))

    def _measure(self, seen: dict[str, Any]) -> dict[str, Any]:
        config, inputs = seen["config"], seen["inputs"]
        result = {**self._judge(seen["dataset"], seen["model"], config["recipe"], config["device"]), "inputs": inputs, "at": now()}
        result["rehearsal"] = self._rehearsal(seen["project_id"], inputs)
        self.store.save_check(seen["project_id"], inputs, result)
        return {**result, "current": True}

    def _rehearsal(self, project_id: str, inputs: str | None) -> dict[str, Any] | None:
        """What the last rehearsal with these settings really measured."""
        done = [j for j in self.store.list_jobs(project_id=project_id, kind="rehearse") if j["state"] == state.SUCCEEDED and j["spec"]["inputs"] == inputs]
        if not inputs or not done:
            return None
        facts = done[-1]["result"]
        kept = {k: facts[k] for k in ("seconds_per_step", "planned_steps", "memory", "device", "precision")}
        return {"job_id": done[-1]["id"], "at": done[-1]["finished_at"], **kept, "training_seconds": facts["seconds_per_step"] * facts["planned_steps"]}

    # --- training -------------------------------------------------------------------------------------------------

    def _ready(self, identifier: str, accept: str | None) -> dict[str, Any]:
        seen = self._snapshot(identifier)
        self._gate(self._measure(seen), evidence(seen["model"]), accept)
        self.models.intact(seen["model"])
        return seen

    @staticmethod
    def _gate(found: dict[str, Any], level: str | None, accept: str | None) -> None:
        if found["verdict"] == "blocked":
            raise _refuse("preflight_blocked", "This cannot start yet.", "Settle the points in red, then measure again.", status=409, details=found)
        if (found["verdict"] != "ready" or level in PUBLISHED) and accept != found["inputs"]:
            raise _refuse(
                "confirm_budget",
                "Read the preflight result, then confirm it.",
                "Nothing was started.",
                status=409,
                details={**found, "accept": found["inputs"]},
            )

    def _training_spec(self, seen: dict[str, Any]) -> dict[str, Any]:
        config, dataset, model = seen["config"], seen["dataset"], seen["model"]
        level = evidence(model)
        toy = level == "simulation"
        held = self.space.studio.load(dataset["id"], "validation")
        samples = [r["prompt"] for r in held[:3]] if reports.is_diagnostic(dataset) else [[{"role": "user", "content": text}] for text in _NEUTRAL]
        card = self.dataset_card(dataset)
        return {
            "backend": "simulation" if toy else "transformers",
            "environment": None if toy else self._environment(config["device"])["name"],
            "evidence": level,
            "device": "cpu" if toy else self._environment(config["device"])["device"],
            "inputs": seen["inputs"],
            "model": self.models.reference(model),
            "dataset": {**{k: card[k] for k in ("id", "name", "fingerprint")}, **{k: card["details"][k] for k in ("license", "source")}},
            "recipe": config["recipe"],
            "contract": config["contract"],
            "contract_sha256": contracts.fingerprint(config["contract"]),
            "sample_prompts": samples,
            "max_new_tokens": self._answer_limit(dataset),
        }

    def _answer_limit(self, dataset: dict[str, Any]) -> int:
        """Generous on purpose: a base model that explains itself before it answers must not lose because it was cut."""
        longest = max(len(r["completion"]) for r in self.space.studio.load(dataset["id"], "train"))
        return min(1024, max(256, 32 * math.ceil(longest / 1.6 / 32)))

    def _training_inputs(self, dataset_id: str) -> dict[str, list[dict[str, Any]]]:
        kept = ("id", "group", "label", "prompt", "completion")
        return {name: [{k: r[k] for k in kept} for r in self.space.studio.load(dataset_id, name)] for name in ("train", "validation")}

    def train(self, identifier: str, accept: str | None = None) -> dict[str, Any]:
        """Start a training. `accept` is the `inputs` value of the preflight that the user has read."""
        seen = self._ready(identifier, accept)
        return self.jobs.submit("train", identifier, self._training_spec(seen), inputs=self._training_inputs(seen["dataset"]["id"]))

    def rehearse(self, identifier: str, accept: str | None = None) -> dict[str, Any]:
        """Three real steps on the longest examples: measured memory and speed, nothing kept."""
        seen = self._ready(identifier, accept)
        if evidence(seen["model"]) == "simulation":
            raise _refuse("nothing_to_measure", "The simulation takes a few seconds and needs no rehearsal.")
        spec = {**self._training_spec(seen), "rehearsal": True}
        return self.jobs.submit("rehearse", identifier, spec, inputs=self._training_inputs(seen["dataset"]["id"]))

    @staticmethod
    def _trained(_job: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
        """A training that cannot prove itself is a failure, whatever its loss looks like."""
        p = result["proofs"]
        facts = {
            "finite_loss": p["finite_loss"],
            "gradients": p["gradients"]["finite"] and p["gradients"]["largest"] > 0,
            "adapter_changed": p["adapter_changed"],
        }
        facts |= {
            "base_unchanged": p["base_unchanged"],
            **{k: p[k] for k in ("learns_answers_only", "saved_equals_trained", "reloaded_and_generated") if k in p},
        }
        if missing := sorted(k for k, proven in facts.items() if proven is not True):
            raise _refuse(
                "proof_failed",
                f"The training ended, but it could not be proven: {', '.join(missing)}.",
                "Nothing was kept as a result. Read the journal.",
                details={"missing": missing},
            )
        return result

    def checkpoints(self, job_id: str) -> list[dict[str, Any]]:
        return checkpoints.listing(self.jobs.folder(self.store.get_job(job_id)["id"]) / "checkpoints")

    def _resume_point(self, job: dict[str, Any]) -> Path | None:
        """The most recent intact checkpoint of this training or of the one it continued."""
        while job:
            if found := checkpoints.latest_valid(self.jobs.folder(job["id"]) / "checkpoints"):
                return found
            job = self.store.get_job(job["parent_id"]) if job["parent_id"] else None
        return None

    def resume(self, job_id: str, accept: str | None = None) -> dict[str, Any]:
        """Continue a stopped training in a new job. The old one keeps its history."""
        job = self.store.get_job(job_id)
        partial = job["state"] == state.SUCCEEDED and job["result"].get("stop_reason") == "time_budget"
        if job["kind"] != "train" or not (job["state"] in stages.RESUMABLE or partial):
            raise _refuse("nothing_to_resume", "Only a training that stopped before its end can be resumed.", status=409)
        point = self._resume_point(job)
        if point is None:
            raise _refuse("nothing_to_resume", "No intact checkpoint was saved before it stopped.", "Start a new training.", status=409)
        spec = {k: v for k, v in job["spec"].items() if k != "resume"}
        dataset, model = self.store.get_dataset(spec["dataset"]["id"]), self.store.get_model(spec["model"]["id"])
        found = {**self._judge(dataset, model, spec["recipe"], "auto" if spec["environment"] is None else spec["environment"]), "inputs": spec["inputs"]}
        self._gate(found, spec["evidence"], accept)
        self.models.intact(model)
        return self.jobs.submit("train", job["project_id"], {**spec, "resume": {"path": str(point)}}, job_id, inputs=self._training_inputs(dataset["id"]))

    # --- evaluation ---------------------------------------------------------------------------------------------------

    def _finished_training(self, job_id: str) -> dict[str, Any]:
        job = self.store.get_job(job_id)
        if job["kind"] != "train" or job["state"] != state.SUCCEEDED:
            raise _refuse("no_adapter", "This training did not produce an adapter.", "Finish a training first.", status=409)
        self.jobs.check_outputs(job_id, job["result"]["outputs"])
        return job

    def _cases(self, dataset_id: str, criteria: dict[str, Any]) -> list[dict[str, Any]]:
        splits = self.store.get_dataset(dataset_id)["info"]["report"]["splits"]
        held = [{**r, "split": name} for name in ("test", "ood") if name in splits for r in self.space.studio.load(dataset_id, name)]
        return held + (general.cases() if criteria["retention_drop_max"] is not None else [])

    def evaluate(self, training_id: str) -> dict[str, Any]:
        """Same questions, same settings, for the base model, the prompt and the adapter."""
        training = self._finished_training(training_id)
        spec, toy = training["spec"], training["spec"]["evidence"] == "simulation"
        self.models.intact(self.store.get_model(spec["model"]["id"]))
        dataset = self.store.get_dataset(spec["dataset"]["id"])
        train = self.space.studio.load(dataset["id"], "train")
        cases = self._cases(dataset["id"], spec["contract"])
        written = {}
        if not toy:
            marked = [{**r, "split": "train"} for r in train]
            written = {"prompt": prompts.engineered(marked) if reports.is_diagnostic(dataset) else reports.few_shot(train, spec["recipe"]["seed"])}
        kept = ("backend", "environment", "evidence", "device", "model", "dataset", "contract", "contract_sha256", "max_new_tokens", "inputs")
        full = {
            **{k: spec[k] for k in kept},
            "adapter": {"path": str(self.jobs.folder(training_id) / "adapter"), "sha256": stages.adapter_hash(training)},
            "sizes": {
                "base": self.store.get_model(spec["model"]["id"])["info"]["weight_bytes"],
                "adapter": next(o["size"] for o in training["result"]["outputs"] if o["path"].endswith("adapter_model.safetensors")),
            },
            "contenders": ["base", "adapter"] if toy else ["base", "prompt", "adapter"],
            "prompts": written,
        }
        return self.jobs.submit("evaluate", training["project_id"], full, training_id, inputs={"cases": reports.without_answers(cases)})

    def _evaluated(self, job: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
        """Score in the application, where the expected answers are."""
        spec, folder = job["spec"], self.jobs.folder(job["id"])
        reload = result["reload"]
        if not reload or not reload["of"] or reload["identical"] != reload["of"]:
            raise _refuse(
                "reload_mismatch", "After reloading, the adapter did not write the same text as at the end of its training.", "Do not trust it. Train again."
            )
        dataset = self.store.get_dataset(spec["dataset"]["id"])
        answers = {name: {r["id"]: r for r in fsio.read_jsonl(folder / "output" / f"{name}.jsonl")} for name in spec["contenders"]}
        cases, train = self._cases(dataset["id"], spec["contract"]), self.space.studio.load(dataset["id"], "train")
        report = reports.build(spec, result, dataset, train, cases, answers)
        report |= {
            "test_set_uses": 1 + self._uses(spec["dataset"]["fingerprint"]),
            "training": self.brief(self.store.get_job(job["parent_id"])),
            "prompts": spec["prompts"],
        }
        fsio.write_json(folder / "report.json", report)
        return {**result, "verdict": report["verdict"], "main": report["main"], "report_sha256": fsio.sha256_file(folder / "report.json")}

    def _uses(self, fingerprint: str) -> int:
        """How many times this test set was looked at. The more often, the more the best result owes to chance."""
        done = (j for j in self.store.list_jobs(kind="evaluate") if j["state"] == state.SUCCEEDED)
        return self._past_uses().get(fingerprint, 0) + sum(j["spec"]["dataset"]["fingerprint"] == fingerprint for j in done)

    def _past_uses(self) -> dict[str, int]:
        path = self.space.home / "test-set-uses.json"
        return fsio.read_json(path) if path.is_file() else {}

    def _remember_uses(self, jobs: list[dict[str, Any]]) -> None:
        """Deleting a project must not make a test set look unused."""
        counts = self._past_uses()
        for job in jobs:
            if job["kind"] == "evaluate" and job["state"] == state.SUCCEEDED:
                fingerprint = job["spec"]["dataset"]["fingerprint"]
                counts[fingerprint] = counts.get(fingerprint, 0) + 1
        self._save_uses(counts)

    def _save_uses(self, counts: dict[str, int]) -> None:
        if counts != self._past_uses():
            fsio.write_json(self.space.home / "test-set-uses.json", counts)

    def report(self, job_id: str) -> dict[str, Any]:
        job = self.store.get_job(job_id)
        if job["kind"] != "evaluate" or job["state"] != state.SUCCEEDED:
            raise _refuse("no_report", "This evaluation has no report.", status=404)
        path = self.jobs.folder(job_id) / "report.json"
        if fsio.sha256_file(path) != job["result"]["report_sha256"]:
            raise _refuse("report_changed", "This report was modified after the evaluation.", "Evaluate again.", status=409)
        return fsio.read_json(path)

    # --- exports ------------------------------------------------------------------------------------------------------------

    def export(self, training_id: str, name: str | None = None) -> dict[str, Any]:
        training = self._finished_training(training_id)
        spec, result = training["spec"], training["result"]
        model = self.store.get_model(spec["model"]["id"])
        self.models.intact(model)
        done = [
            j
            for j in self.store.list_jobs(project_id=training["project_id"], kind="evaluate")
            if j["parent_id"] == training_id and j["state"] == state.SUCCEEDED
        ]
        report = self.report(done[-1]["id"]) if done else None
        if report:  # counted again now: the attempts made since the evaluation matter too
            report["test_set_uses"] = self._uses(spec["dataset"]["fingerprint"])
        splits = {k: v["records"] for k, v in self.store.get_dataset(spec["dataset"]["id"])["info"]["report"]["splits"].items()}
        kept = (
            "steps",
            "stop_reason",
            "resumed_from_step",
            "loss",
            "best_validation",
            "device",
            "precision",
            "versions",
            "proofs",
            "trainable_parameters",
            "tokens",
            "memory",
            "seconds",
        )
        base = {k: spec["model"][k] for k in ("name", "kind", "repo", "revision", "license", "fingerprint")}
        base["files"] = [f for f in model["info"]["files"] if f["path"].endswith((".safetensors", ".json", ".jinja"))]
        facts = {
            "name": self._name(name or self.store.get_project(training["project_id"])["name"]),
            "evidence": spec["evidence"],
            "kind": "forge-simulation" if spec["evidence"] == "simulation" else "peft-lora",
            "base_model": base,
            "dataset": {**{k: spec["dataset"][k] for k in ("name", "fingerprint", "license", "source")}, "splits": splits},
            "training": {"job_id": training_id, "device": "cpu", "recipe": spec["recipe"], **{k: result[k] for k in kept if k in result}},
            "contract": spec["contract"],
            "evaluation": {
                **{k: report[k] for k in ("verdict", "scorer", "main", "criteria", "not_measured")},
                "test_set_uses": self._uses(spec["dataset"]["fingerprint"]),
            }
            if report
            else None,
        }
        return self._exports.create(training, facts, reports.shareable(report) if report else None, done[-1]["id"] if done else None)

    def exports(self) -> list[dict[str, Any]]:
        return self._exports.listing()

    def export_info(self, identifier: str) -> dict[str, Any]:
        return self._exports.info(identifier)

    def export_file(self, identifier: str) -> Path:
        return self._exports.file(identifier)

    def import_export(self, archive: Path) -> dict[str, Any]:
        return self._exports.import_file(Path(archive))

    def verify_export(self, identifier: str) -> dict[str, Any]:
        return self._exports.verify(identifier)

    # --- jobs -----------------------------------------------------------------------------------------------------------------

    @staticmethod
    def brief(job: dict[str, Any]) -> dict[str, Any]:
        spec, result = job["spec"], job["result"] or {}
        kept = {k: job[k] for k in ("id", "kind", "state", "project_id", "parent_id", "created_at", "started_at", "finished_at", "error")}
        facts = {
            k: result[k]
            for k in ("steps", "loss", "seconds", "seconds_per_step", "stop_reason", "resumed_from_step", "stopped_at_step", "verdict")
            if k in result
        }
        difference = (result.get("main") or {}).get("difference") if job["kind"] == "evaluate" else None
        named = {"model": (spec.get("model") or {}).get("name"), "dataset": spec["dataset"]["name"] if isinstance(spec.get("dataset"), dict) else None}
        return {
            **kept,
            "evidence": spec.get("evidence"),
            "inputs": spec.get("inputs"),
            "recipe": spec.get("recipe"),
            **named,
            **facts,
            "difference": difference,
        }

    def job(self, job_id: str) -> dict[str, Any]:
        job = self.store.get_job(job_id)
        resumable = job["kind"] == "train" and job["state"] in stages.RESUMABLE and self._resume_point(job) is not None
        return {**job, "moves": self.store.job_moves(job_id), "heartbeat": self.jobs.heartbeat(job_id), "resumable": resumable}

    def cancel(self, job_id: str, force: bool = False) -> dict[str, Any]:
        return self.jobs.cancel(job_id, force=force)

    def finish(self, job_id: str, on_event: Callable[[dict], None] | None = None) -> dict[str, Any]:
        """Wait for a job and turn a failure into an error."""
        done = self.jobs.wait(job_id, _WAIT, on_event)
        if done["state"] != state.SUCCEEDED:
            error = done["error"] or {"code": done["state"], "message": f"The job was {done['state']}."}
            raise _refuse(error["code"], error["message"], error.get("hint", ""), details={"job_id": job_id, **(error.get("details") or {})})
        return done

    # --- demonstration ----------------------------------------------------------------------------------------------------------

    def demo_project(self) -> dict[str, Any]:
        """The bundled corpus and the toy model, ready to run. No download, no graphics card."""
        dataset, model = self.add_diagnostic(), self.models.simulation()
        goal = "Walk the whole path in under a minute. The model is a toy: its scores say nothing about language models."
        return self.create_project("Forge Diagnostic (simulation)", goal, {"dataset_id": dataset["id"], "model_id": model["id"]})

    def demo(self, say: Callable[[str, dict[str, Any]], None] = lambda step, facts: None, project_id: str | None = None) -> dict[str, Any]:
        """Run every stage of a project one after the other."""
        project = self.project(project_id) if project_id else self.demo_project()
        say("project", project)
        say("preflight", self.preflight(project["id"]))
        training = self.finish(self.train(project["id"])["id"])
        say("training", training)
        evaluation = self.finish(self.evaluate(training["id"])["id"])
        say("evaluation", self.report(evaluation["id"]))
        made = self.export(training["id"])
        self.finish(made["job_id"])
        export = self.export_info(made["id"])
        say("export", export)
        return {
            "project_id": project["id"],
            "dataset_id": project["config"]["dataset_id"],
            "model_id": project["config"]["model_id"],
            "training_id": training["id"],
            "evaluation_id": evaluation["id"],
            "export_id": made["id"],
            "verdict": evaluation["result"]["verdict"],
            "adapter_sha256": stages.adapter_hash(training),
            "export_sha256": export["manifest_sha256"],
        }

    def upload(self, name: str, *, missing_ok: bool = False) -> Path:
        """Where the pieces of one file are put together. The name is random and chosen by the page."""
        if len(name) != 32 or set(name) - set("0123456789abcdef"):
            raise _refuse("invalid_query", "This upload name is not valid.")
        path = self.space.path("cache", f"upload-{name}")
        if not missing_ok and not path.is_file():
            raise _refuse("upload_interrupted", "The file was not received completely.", "Send it again.")
        return path

    def claim(self, name: str) -> Path:
        """Take a complete upload out of reach of the page: it is read once, and nothing can change it any more."""
        with self._uploads:  # on Windows, two simultaneous moves of one file can both succeed
            target = self.space.path("cache", f"upload-{name}.{fsio.secrets.token_hex(4)}")
            os.replace(self.upload(name), target)
        return target

    def receive(self, name: str, offset: int, data: bytes, limit: int) -> int:
        """Add one piece. Sending the same piece twice changes nothing, so a page may repeat it after a silence."""
        path = self.upload(name, missing_ok=True)
        if offset == 0:
            for left in self.space.path("cache").glob("upload-*"):  # a page that was closed never finishes its file
                if time.time() - left.stat().st_mtime > 3600:
                    left.unlink(missing_ok=True)
        if shutil.disk_usage(self.space.home).free < 500 * 10**6:
            raise _refuse("disk_space", "Not enough disk space for this file.", "Free some space, or move the workspace to another disk.")
        if offset + len(data) > limit:
            path.unlink(missing_ok=True)
            raise _refuse("file_too_large", f"The limit is {limit // 2**20} MB.", status=413)
        if offset > (path.stat().st_size if path.is_file() else 0):
            raise _refuse("upload_interrupted", "The file was not received completely.", "Send it again.")
        with self._uploads, open(path, "r+b" if path.is_file() else "xb") as file:
            file.seek(offset)
            file.write(data)
        return offset + len(data)

    def usage(self) -> dict[str, int]:
        """Bytes used by each folder of the workspace."""
        found = {}
        for name in ("datasets", "models", "jobs", "exports", "envs", "cache"):
            found[name] = sum(p.stat().st_size for p in (self.space.home / name).rglob("*") if p.is_file())
        return {**found, "free": shutil.disk_usage(self.space.home).free}
