"""laforge: every stage from a terminal, for people and for scripts (--json)."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from . import __version__
from .app import Forge
from .arena import contract as contracts
from .datasets.build import DEFAULTS
from .datasets.readers import MAX_BYTES
from .diagnostic import corpus
from .errors import ForgeError, not_found
from .ids import check_id
from .jobs import state

ASK = 3  # exit code: an agreement is needed, nothing was done
EVIDENCE = {
    "simulation": "SIMULATION (a toy, not a language model)",
    "micro": "MICRO (real libraries, tiny network)",
    "real": "REAL (published model)",
    "local": "LOCAL MODEL (from a folder, origin not checked)",
}
VERDICTS = {
    "improved": "Improved: demonstrated on the criteria fixed before training.",
    "improved_with_regressions": "Improved, but at least one safeguard failed.",
    "not_demonstrated": "Not demonstrated: the difference is too small or too uncertain.",
    "closer_wording": "Closer to the expected wording. This does not show that the facts are right.",
    "closer_wording_with_regressions": "Closer to the expected wording, but at least one safeguard failed.",
    "worse": "Worse than the base model.",
    "incomplete": "Incomplete: some criteria could not be measured.",
}
# What blocks the sealing of a dataset -> the options that settle it.
REMEDIES = {
    "unusable_rows": "--drop invalid",
    "sensitive_data": "--redact, --drop sensitive or --accept-sensitive",
    "exact_duplicates": "--drop duplicates",
    "conflicting_answers": "--drop conflicts",
    "leakage": "--column group=<column that names the family>",
    "no_split": "--shares 70/10/20, or --column split=<column>",
    "missing_source": "--source <where the data comes from>",
    "missing_license": "--license <licence of the data>",
}
CONTENDERS = {
    "base": "Base model",
    "prompt": "Base model + long prompt",
    "adapter": "Base model + adapter",
    "rules": "Hand-written rules",
    "nearest": "Closest training example",
}


def gb(value: float | None) -> str:
    return "?" if value is None else f"{value / 1e9:.2f} GB"


def percent(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.1f}%"


def duration(seconds: float | None) -> str:
    return "-" if seconds is None else f"{seconds * 1000:.2f} ms" if seconds < 0.1 else f"{seconds:.2f} s"


def table(rows: list[list[Any]], head: list[str]) -> str:
    cells = [[str(c) if c is not None else "-" for c in row] for row in [head, *rows]]
    widths = [max(len(r[i]) for r in cells) for i in range(len(head))]
    lines = ["  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip() for r in cells]
    return "\n".join([lines[0], "  ".join("-" * w for w in widths), *lines[1:]])


class Session:
    """One call of the command line."""

    def __init__(self, options: argparse.Namespace):
        self.options, self.forge = options, Forge(options.home)
        self.forge.jobs.settle()  # a worker that died with its session must not look alive

    # --- identifiers: the full one, the start of its random part, or the name of a project ---------------

    def _pick(self, kind: str, text: str, items: list[dict[str, Any]]) -> str:
        try:
            return check_id(text, kind)
        except ForgeError:
            found = [i for i in items if i["id"].rsplit("-", 1)[-1].startswith(text.lower()) or (kind == "project" and i["name"] == text)]
        if len(found) == 1:
            return found[0]["id"]
        if found:
            raise ForgeError("ambiguous", f"Several identifiers start with {text!r}.", "Give a few more characters.")
        raise not_found(kind, text)

    def project(self, text: str) -> str:
        return self._pick("project", text, self.forge.store.list_projects())

    def dataset(self, text: str) -> str:
        return self._pick("dataset", text, self.forge.store.list_datasets())

    def model(self, text: str) -> str:
        return self._pick("model", text, self.forge.store.list_models())

    def job(self, text: str) -> str:
        return self._pick("job", text, self.forge.store.list_jobs())

    def result_of(self, text: str, stage: str) -> str:
        """A job, or the current result of a project."""
        try:
            return self.job(text)
        except ForgeError:
            found = next(s for s in self.forge.project(self.project(text))["stages"] if s["key"] == stage)
        if found["state"] != "done":
            raise ForgeError("stage_not_done", f"The {stage} of this project is {found['state']}.", f"Finish the {stage} first.")
        return found["job_id"]

    def target(self, what: str) -> str:
        """The word after the action, or an error that says which one is missing."""
        if text := getattr(self.options, "target", None):
            return text
        raise ForgeError("argument_needed", f"This command needs {what}.", f"laforge {self.options.command} {self.options.action} <{what.split(' ', 1)[-1]}>")

    # --- output -----------------------------------------------------------------------------------------------

    def show(self, value: Any, text: str) -> None:
        print(json.dumps(value, ensure_ascii=True, indent=2) if self.options.json else text)

    def say(self, text: str) -> None:
        """Progress for people. Kept away from the JSON result."""
        print(text, file=sys.stderr if self.options.json else sys.stdout, flush=True)

    def agree(self, error: ForgeError) -> None:
        """Show what will happen and wait for a clear yes."""
        self.say(error.message)
        for check in (error.details or {}).get("checks", []):
            if check["level"] != "ok":
                self.say(f"  [{check['level']}] {check['message']} {check['hint']}")
        for key, need in ((error.details or {}).get("budget") or {}).items():
            if isinstance(need, dict) and need.get("measured_free") is not None:
                wanted = need["estimated"]["expected"] if isinstance(need["estimated"], dict) else need["estimated"]
                self.say(f"  {key}: about {gb(wanted)} needed (estimate), {gb(need['measured_free'])} free (measured)")
        if self.options.yes:
            return
        try:
            answer = input("Type yes to continue: ") if sys.stdin.isatty() else ""
        except EOFError:  # Windows presents its empty device as a terminal
            answer = ""
        if answer.strip().lower() not in ("yes", "y"):
            raise ForgeError("consent_needed", f"{error.message} Nothing was started.", "Run the command again with --yes, or answer yes.")

    def with_consent(self, action, key: str):
        """Try, show the exact cost, ask, then try again with the value that was shown."""
        try:
            return action(None)
        except ForgeError as error:
            if error.code not in ("consent_needed", "confirm_budget", "confirm_delete"):
                raise
            self.agree(error)
            return action(error.details[key])

    def follow(self, job: dict[str, Any]) -> dict[str, Any]:
        """Wait for the end. The first Ctrl+C asks for a clean stop."""
        last = [0]

        def on_event(event: dict[str, Any]) -> None:
            if event["type"] == "phase":
                self.say(f"  {event['name'].replace('_', ' ')}{' ' + event['file'] if event.get('file') else ''}")
            elif event["type"] == "metric" and "loss" in event and (event["step"] == 1 or event["step"] - last[0] >= 10):
                last[0] = event["step"]
                self.say(f"  step {event['step']}  loss {event['loss']:.4f}")
            elif event["type"] == "metric" and event.get("total"):
                self.say(f"  {gb(event['step'])} of {gb(event['total'])}") if event["step"] - last[0] > event["total"] / 20 else None
                last[0] = event["step"] if event["step"] - last[0] > event["total"] / 20 else last[0]
            elif event["type"] in ("warning", "checkpoint"):
                self.say(f"  {event.get('message') or 'checkpoint ' + event['name']}")

        try:
            return self.forge.finish(job["id"], on_event)
        except KeyboardInterrupt:
            self.say("Stopping cleanly and keeping a checkpoint. Press Ctrl+C again to leave at once.")
            self.forge.cancel(job["id"])
            return self.forge.finish(job["id"], on_event)

    # --- commands: looking ----------------------------------------------------------------------------------------

    def status(self) -> None:
        machine, view = self.forge.machine(), self.forge.overview()
        memory = machine["memory"]
        lines = [f"Local AI Forge {__version__}, workspace {view['home']}", f"Memory: {gb(memory['available'])} free of {gb(memory['total'])}"]
        lines.append(f"Memory the system can still promise: {gb(memory['commit_available'])} of {gb(memory['commit_total'])}")
        lines += [f"Graphics card: {g['name']}, {gb(g['free'])} free of {gb(g['total'])}, driver {g['driver']}" for g in machine["gpus"]] or [
            "Graphics card: none found"
        ]
        lines.append(f"Disk: {gb(machine['disk']['free'])} free")
        for env in view["environments"]:
            told = (
                "ready"
                if env["ready"]
                else f"not installed ({env['packages']} packages, {gb(env['download_bytes'])} to download)"
                if env["problem"] == "missing"
                else env["problem"]
            )
            lines.append(f"Environment {env['name']}: {told}")
        lines += [f"Running: {j['kind']} {j['id']}" for j in view["active"]]
        self.show({"machine": machine, **view}, "\n".join(lines))

    def jobs(self) -> None:
        wanted = self.project(self.options.project) if self.options.project else None
        found = [self.forge.brief(j) for j in reversed(self.forge.store.list_jobs(project_id=wanted))]
        rows = [[j["id"], j["kind"], j["state"], j["evidence"], (j["error"] or {}).get("code") or j.get("verdict"), j["created_at"][:19]] for j in found]
        self.show(found, table(rows, ["job", "kind", "state", "evidence", "result", "created"]) if rows else "No job yet. Try: laforge demo")

    def log(self) -> None:
        identifier = self.job(self.options.job)
        self.show({"log": self.forge.jobs.log_tail(identifier)}, self.forge.jobs.log_tail(identifier) or "The journal is empty.")

    def cancel(self) -> None:
        job = self.forge.cancel(self.job(self.options.job), self.options.force)
        end = time.monotonic() + 3  # long enough to see a worker that stops at once, or that is stopped by force
        while job["state"] not in state.TERMINAL and time.monotonic() < end:
            self.forge.jobs.settle()
            time.sleep(0.1)
            job = self.forge.store.get_job(job["id"])
        self.show(self.forge.brief(job), f"{job['id']}: {job['state']}")

    def _delete(self, kind: str, identifier: str) -> None:
        self.with_consent(lambda accept: self.forge.delete(kind, identifier, accept), "accept")
        self.show({"deleted": identifier}, f"Deleted: {identifier}")

    # --- commands: preparing -----------------------------------------------------------------------------------------

    def env(self) -> None:
        if self.options.action == "install":
            made = self.with_consent(
                lambda size: self.forge.jobs.submit("create_env", None, self.forge.envs.install_spec(self.options.name, size)), "download_bytes"
            )
            self.follow(made)
        found = self.forge.envs.listing()
        rows = [[e["name"], "ready" if e["ready"] else e["problem"], e["packages"], gb(e["download_bytes"]), e["versions"].get("torch")] for e in found]
        self.show(found, table(rows, ["environment", "state", "packages", "download", "torch"]))

    def _models(self, chosen: str | None = None) -> None:
        found = [m for m in self.forge.models.listing() if chosen in (None, m["id"])]
        rows = [[m["id"], m["name"], m["evidence"], m["parameters"], m["license"], m["present"]] for m in found]
        self.show(found[0] if chosen else found, table(rows, ["model", "name", "evidence", "parameters", "licence", "on disk"]) if rows else "No model yet.")

    def model_command(self) -> None:
        action, forge = self.options.action, self.forge
        if action == "catalog":
            view = forge.models.catalog()
            rows = [
                [m["slug"], m["license"], gb(m["download_bytes"]), gb(m["needs"]["lora"]["expected"]), gb(m["needs"]["qlora"]["expected"]), m["support"]]
                for m in view["models"]
            ]
            return self.show(view, table(rows, ["model", "licence", "download", "LoRA needs (estimate)", "QLoRA needs (estimate)", "architecture"]))
        if action == "simulation":
            return self._models(forge.models.simulation()["id"])
        if action == "add":
            return self._models(forge.models.add_local(self.target("the folder of a model"))["id"])
        if action == "delete":
            return self._delete("model", self.model(self.target("a model")))
        if action == "download":
            slug = self.target("a name of the catalog")
            made = self.follow(self.with_consent(lambda size: forge.models.download(slug, size), "download_bytes"))
            return self._models(made["result"]["model_id"])
        if action == "micro":
            dataset = self.dataset(self.options.target) if self.options.target else forge.add_diagnostic()["id"]
            return self._models(self.follow(forge.make_micro(dataset))["result"]["model_id"])
        return self._models()

    def _decide(self, made: dict[str, Any]) -> dict[str, Any]:
        """Apply the options shared by `dataset import` and `dataset change`."""
        given, now = self.options, made["info"]["decisions"]
        changes: dict[str, Any] = {"details": {k: v for k, v in (("source", given.source), ("license", given.license)) if v}}
        if given.column:
            if wrong := [c for c in given.column if "=" not in c]:
                raise ForgeError("invalid_mapping", f"{wrong[0]!r} is not of the form ROLE=COLUMN.", "For example: --column prompt=question")
            columns = dict(c.split("=", 1) for c in given.column)
            split = columns.pop("split", None)
            mapping = {**now["mapping"], **columns}
            if "messages" in columns:
                mapping |= {"kind": "messages", "prompt": None, "completion": None, "system": None}
            elif {"prompt", "completion"} & set(columns):
                mapping |= {"kind": "prompt_completion", "messages": None}
            changes["mapping"] = mapping
            if "group" in columns:
                changes["grouping"] = "field"
            if split:
                changes["split"] = {"field": split}
        if given.drop:
            changes["drop"] = [] if "nothing" in given.drop else sorted({*now["drop"], *given.drop})
        if given.redact:
            changes["redact"] = True
        if given.accept_sensitive:
            changes["acknowledged"] = ["sensitive_data"]
        if given.shares:
            try:
                train, validation, test = (float(part) / 100 for part in given.shares.split("/"))
            except ValueError:
                raise ForgeError("invalid_split", f"{given.shares!r} is not of the form TRAIN/VALIDATION/TEST.", "For example: --shares 70/10/20") from None
            changes["split"] = {"train": train, "validation": validation, "test": test, "seed": now["split"].get("seed", DEFAULTS["split"]["seed"])}
        return self.forge.space.studio.decide(made["id"], changes)

    @staticmethod
    def _defects(made: dict[str, Any]) -> list[str]:
        """What must be settled, where it is, and with which option."""
        report = made["info"]["report"]
        if report is None:
            return [f"Name the columns: --column prompt=... --column completion=... (columns: {', '.join(made['info']['fields'])})"]
        pairs = report["duplicates"]
        found = {
            "unusable_rows": [f"row {i['row']}: {i['message']}" for i in report["issues"] if i["severity"] == "error"],
            "sensitive_data": [f"{e['record']}: {e['code'].replace('_', ' ')}, {e['excerpt']}" for e in report["sensitive"]["examples"]],
            "exact_duplicates": [f"same example: {', '.join(ids)}" for ids in pairs["exact_examples"]],
            "conflicting_answers": [f"same question, different answers: {', '.join(ids)}" for ids in pairs["conflicting_examples"]],
            "no_split": [(report["split_error"] or {}).get("message", "")],
        }
        lines = []
        for code in report["blocking"]:
            lines.append(f"  {code.replace('_', ' ')}: {REMEDIES[code]}")
            lines += [f"    {text}" for text in found.get(code, [])[:5]]
        return ["To settle before sealing:", *lines] if lines else []

    def dataset_command(self) -> int | None:
        action, forge, studio = self.options.action, self.forge, self.forge.space.studio
        if action == "diagnostic":
            made = forge.add_diagnostic()
        elif action == "import":
            path = Path(self.target("a file"))
            if not path.is_file():
                raise ForgeError("missing_file", f"{path} does not exist.")
            if path.stat().st_size > MAX_BYTES:  # before it fills the memory
                raise ForgeError("file_too_large", f"The limit is {MAX_BYTES // 2**20} MB.", "Split the file.")
            made = studio.import_file(self.options.name or path.stem, path.name, path.read_bytes())
            try:
                made = self._decide(made)
            except BaseException:  # a refused import must not leave a copy of the data behind
                forge.delete("dataset", made["id"], sure=True)
                raise
        elif action == "change":
            made = forge.store.get_dataset(self.dataset(self.target("a dataset")))
            made = self._decide(made)
            if self.options.name:
                made = studio.rename(made["id"], self.options.name)
        elif action == "seal":
            identifier = self.dataset(self.target("a dataset"))
            try:
                made = studio.seal(identifier)
            except ForgeError as error:
                if error.code != "dataset_not_ready":
                    raise
                hint = "\n".join([*self._defects(forge.store.get_dataset(identifier)), f"Settle them with: laforge dataset change {identifier} <options>"])
                raise ForgeError(error.code, error.message, hint, details=error.details) from None
        elif action == "verify":
            problems = studio.verify(self.dataset(self.target("a dataset")))
            self.show(problems, "\n".join(f"{p['path']}: {p['problem']}" for p in problems) or "Intact: every file matches its fingerprint.")
            return 1 if problems else 0
        elif action == "delete":
            return self._delete("dataset", self.dataset(self.target("a dataset")))
        elif action == "show":
            made = forge.store.get_dataset(self.dataset(self.target("a dataset")))
        else:
            found = forge.datasets()
            rows = [[d["id"], d["name"], d["status"], d["records"], d["details"]["license"]] for d in found]
            return self.show(
                found, table(rows, ["dataset", "name", "state", "examples", "licence"]) if rows else "No dataset yet. Try: laforge dataset diagnostic"
            )
        card = forge.dataset_card(made)
        parts = ", ".join(f"{k} {v['records']}" for k, v in (card["splits"] or {}).items())
        lines = [
            f"{card['id']}  {card['name']}  ({card['status']})",
            f"Examples: {card['records']} ({parts})",
            f"Fingerprint: {card['fingerprint'] or 'none until it is sealed'}",
        ]
        defects = self._defects(made) if card["status"] == "draft" else []
        self.show({**card, "defects": defects}, "\n".join([*lines, *defects]))
        return None

    def project_command(self) -> None:
        forge, action = self.forge, self.options.action
        if action == "list":
            found = forge.overview()["projects"]
            rows = [[p["id"], p["name"], p["evidence"], p["next"] or "complete", p["verdict"]] for p in found]
            return self.show(found, table(rows, ["project", "name", "evidence", "next stage", "verdict"]) if rows else "No project yet. Try: laforge demo")
        if action == "new":
            config = {k: v for k, v in (("dataset_id", self._maybe("dataset")), ("model_id", self._maybe("model")), ("profile", self.options.profile)) if v}
            made = forge.create_project(self.target("a name"), self.options.goal or "", config or None)
        elif action == "copy":
            made = forge.duplicate(self.project(self.target("a project")))
        elif action == "delete":
            return self._delete("project", self.project(self.target("a project")))
        elif action == "set":
            made = self._set(self.project(self.target("a project")))
        else:
            made = forge.project(self.project(self.target("a project")))
        lines = [f"{made['id']}  {made['name']}", f"Evidence: {EVIDENCE.get(made['evidence'], 'no model chosen yet')}"]
        lines += [f"  {s['key']:<11}{s['state']:<10}{(s['seal'] or '')[:12]}" for s in made["stages"]]
        self.show(made, "\n".join(lines))

    def _maybe(self, kind: str) -> str | None:
        text = getattr(self.options, kind)
        return getattr(self, kind)(text) if text else None

    def _set(self, identifier: str) -> dict[str, Any]:
        """key=value pairs: a setting of the project, of its recipe or of its criteria."""
        config = self.forge.project(identifier)["config"]
        changes: dict[str, Any] = {}
        for pair in self.options.pairs:
            key, _, text = pair.partition("=")
            try:
                value = json.loads(text)
            except ValueError:
                value = text
            if key in ("dataset", "model"):
                changes[f"{key}_id"] = getattr(self, key)(text)
            elif key in ("profile", "device"):
                changes[key] = value
            elif key in contracts.default("text.v1") and key not in config["recipe"] and not config["contract"]:
                raise ForgeError("invalid_contract", f"{key!r} is a criterion.", "Choose a dataset and a model first: the criteria depend on them.")
            elif config["contract"] and key in config["contract"] and key not in config["recipe"]:  # `seed` means the one of the training
                changes.setdefault("contract", dict(config["contract"]))[key] = value
            else:
                changes.setdefault("recipe", dict(config["recipe"]))[key] = value
        return self.forge.configure(identifier, changes)

    # --- commands: working -----------------------------------------------------------------------------------------------

    def preflight(self) -> None:
        found = self.forge.preflight(self.project(self.options.project))
        lines = [f"Verdict: {found['verdict'].replace('_', ' ')}", *(f"  [{c['level']}] {c['message']} {c['hint']}".rstrip() for c in found["checks"])]
        for key in ("accelerator", "memory", "commit", "disk"):
            if need := found["budget"].get(key):
                wanted = need["estimated"]["expected"] if isinstance(need["estimated"], dict) else need["estimated"]
                lines.append(f"  {key}: about {gb(wanted)} needed (estimate), {gb(need['measured_free'])} free (measured)")
        if measured := found["rehearsal"]:
            minutes = measured["training_seconds"] / 60
            lines.append(f"  measured: {measured['seconds_per_step']:.2f} s per step, about {minutes:.1f} min for {measured['planned_steps']} steps")
        self.show(found, "\n".join(lines))

    def _trained(self, done: dict[str, Any]) -> None:
        result = done["result"]
        loss, proofs = result.get("loss") or {}, result["proofs"]
        lines = [f"Training {done['id']} finished: {result['steps']} steps, loss {loss.get('first', 0):.4f} to {loss.get('last', 0):.4f}"]
        lines += [f"  adapter changed: {proofs['adapter_changed']}, base model unchanged: {proofs['base_unchanged']}, finite loss: {proofs['finite_loss']}"]
        lines += ["A lower loss is not a proof of quality. Next: laforge evaluate " + done["id"].rsplit("-", 1)[-1]]
        self.show(self.forge.brief(done), "\n".join(lines))

    def train(self) -> None:
        project = self.project(self.options.project)
        self._trained(self.follow(self.with_consent(lambda accept: self.forge.train(project, accept), "accept")))

    def rehearse(self) -> None:
        project = self.project(self.options.project)
        self.follow(self.with_consent(lambda accept: self.forge.rehearse(project, accept), "accept"))
        self.options.project = project
        self.preflight()

    def resume(self) -> None:
        job = self.job(self.options.job)
        self._trained(self.follow(self.with_consent(lambda accept: self.forge.resume(job, accept), "accept")))

    def evaluate(self) -> None:
        self._report(self.follow(self.forge.evaluate(self.result_of(self.options.target, "training")))["id"])

    def report(self) -> None:
        self._report(self.result_of(self.options.target, "evaluation"))

    def _report(self, identifier: str) -> None:
        report = self.forge.report(identifier)
        rows = []
        for name, parts in report["summary"]["contenders"].items():
            cells = [parts.get(split, {}).get("metrics", {}).get("correct") for split in ("test", "ood", "general")]
            speed = (parts.get("test") or {}).get("speed") or {}
            scores = [f"{c['count']}/{c['of']} ({percent(c['rate'])})" if c else "not measured" for c in cells]
            rows.append([CONTENDERS.get(name, name), *scores, duration(speed.get("median_seconds"))])
        main = report["main"]
        lines = [f"Evidence: {EVIDENCE[report['evidence']]}", table(rows, ["contender", "test", "out of distribution", "general", "median time"]), ""]
        if main:
            metric = {"overlap": "shared words"}.get(report["contract"]["primary"], "exact answers" if report["scorer"] == "text.v1" else "right verdicts")
            interval = f"{report['contract']['confidence']:.0%} interval {percent(main['low'])} to {percent(main['high'])}, {main['families']} families"
            lines.append(f"Adapter minus base, {metric}: {percent(main['difference'])} ({interval})")
        for c in report["criteria"]:
            told = "not measured" if c["passed"] is None else "pass" if c["passed"] else "fail"
            lines.append(f"  {told:<13}{c['code']}: {percent(c['value'])} (limit {percent(c['threshold'])})")
        lines.append(f"Uses of this test set so far: {report['test_set_uses']}")
        lines += [f"Verdict. {VERDICTS[report['verdict']]}", f"Not measured: {', '.join(report['not_measured'])}"]
        self.show({"id": identifier, **report}, "\n".join(lines))

    def _export(self, identifier: str) -> dict[str, Any]:
        view = self.forge.export_info(identifier)
        proof = (view["manifest"] or {}).get("verification", {})
        if view["status"] == "verified":
            text = f"Export {identifier}: files verified, {proof['identical']} of {proof['of']} samples identical after reloading in another process."
            if view["origin"] == "imported":
                text += "\nIts scores are what its sender wrote. They were not measured here."
        else:
            text = f"Export {identifier}: {view['status']} ({view.get('reason') or (view['error'] or {}).get('message')})"
        self.show(view, text)
        return view

    def export(self) -> None:
        target = Path(self.options.output) if self.options.output else None
        if target and target.exists():
            raise ForgeError("file_exists", f"{target} already exists.", "Choose another name: nothing is overwritten.")
        if target and not target.absolute().parent.is_dir():
            raise ForgeError("missing_file", f"The folder {target.absolute().parent} is missing.", "Create it first, or choose another one.")
        made = self.forge.export(self.result_of(self.options.target, "training"), self.options.name)
        self.follow({"id": made["job_id"]})
        if target:
            shutil.move(self.forge.export_file(made["id"]), target)
        self._export(made["id"])

    def exports_command(self) -> None:
        if self.options.action == "list":
            rows = [[e["id"], e["name"], e["origin"].replace("_", " "), e["evidence"], e["status"]] for e in self.forge.exports()]
            return self.show(self.forge.exports(), table(rows, ["export", "name", "origin", "evidence", "state"]) if rows else "No export yet.")
        identifier = self._pick("export", self.target("an export"), self.forge.exports())
        if self.options.action == "delete":
            return self._delete("export", identifier)
        self._export(identifier)
        return None

    def import_(self) -> None:
        path = Path(self.options.file)
        if not path.is_file():
            raise ForgeError("missing_file", f"{path} does not exist.")
        made = self.forge.import_export(path)
        if made["job_id"]:
            self.follow({"id": made["job_id"]})
        self._export(made["id"])

    def check(self) -> None:
        identifier = self._pick("export", self.options.export, self.forge.exports())
        self.follow({"id": self.forge.verify_export(identifier)["job_id"]})
        self._export(identifier)

    def demo(self) -> None:
        def say(step: str, facts: dict[str, Any]) -> None:
            result = facts.get("result") or {}
            told = {
                "project": f"Project: {facts.get('name')}. SIMULATION: a toy model, no download, no graphics card.",
                "preflight": f"Preflight: {facts.get('verdict')}",
                "training": f"Training: {result.get('steps')} steps, base model unchanged: {(result.get('proofs') or {}).get('base_unchanged')}",
                "evaluation": f"Evaluation: {VERDICTS.get(facts.get('verdict') or '', '')}",
                "export": f"Export: {facts.get('status')}",
            }
            self.say(told[step])

        made = self.forge.demo(say)
        if self.options.json:
            return self.show(made, "")
        self.say("")
        self._report(made["evaluation_id"])
        self.say(f"Adapter SHA-256: {made['adapter_sha256']}")
        self.say(f"The same corpus ({corpus.VERSION}), seed and Python version give the same adapter. Open the interface with: laforge")

    def serve(self) -> None:
        from .server import serve

        serve(self.forge, port=getattr(self.options, "port", 0) or 0, browser=not getattr(self.options, "no_browser", False))


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="laforge", description="Know what fits. Train locally. Prove what improved.")
    root.add_argument("--version", action="version", version=__version__)
    root.add_argument("--home", help="workspace folder (default: ~/.local-ai-forge, or LOCAL_AI_FORGE_HOME)")
    root.add_argument("--json", action="store_true", help="print the result as JSON, and progress on the error output")
    root.add_argument("--yes", action="store_true", help="agree in advance to the cost that is shown")
    commands = root.add_subparsers(dest="command", metavar="command")

    def add(name: str, text: str, *arguments: tuple[str, dict[str, Any]]) -> None:
        sub = commands.add_parser(name, help=text, description=text)
        sub.add_argument("--home", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
        sub.add_argument("--yes", action="store_true", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
        sub.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
        for flag, settings in arguments:
            sub.add_argument(flag, **settings)

    optional = {"nargs": "?"}
    add("serve", "open the interface in the browser (default command)", ("--port", {"type": int, "default": 0}), ("--no-browser", {"action": "store_true"}))
    add("demo", "run every stage offline with the simulation")
    add("status", "show the machine, the environments and the running job")
    add(
        "env",
        "list or install the training environments",
        ("action", {"choices": ["list", "install"]}),
        ("name", {**optional, "choices": ["cpu", "cuda"], "default": "cpu"}),
    )
    add(
        "model",
        "list, download or add base models",
        ("action", {"choices": ["list", "catalog", "download", "add", "micro", "simulation", "delete"]}),
        ("target", optional),
    )
    add(
        "dataset",
        "import, check and seal training data",
        ("action", {"choices": ["list", "diagnostic", "import", "show", "change", "seal", "verify", "delete"]}),
        ("target", optional),
        ("--name", {}),
        ("--source", {"help": "where the data comes from"}),
        ("--license", {"help": "licence of the data"}),
        ("--column", {"action": "append", "metavar": "ROLE=COLUMN", "help": "prompt, completion, group, label, split, id, system or messages"}),
        ("--drop", {"action": "append", "choices": ["invalid", "duplicates", "conflicts", "sensitive", "nothing"], "help": "leave these examples out"}),
        ("--redact", {"action": "store_true", "help": "mask the sensitive data that was found"}),
        ("--accept-sensitive", {"action": "store_true", "help": "keep the sensitive data that was found"}),
        ("--shares", {"metavar": "70/10/20", "help": "training, validation and test, in percent"}),
    )
    add(
        "project",
        "create, show, copy, change or delete a project",
        ("action", {"choices": ["list", "new", "show", "copy", "set", "delete"]}),
        ("target", optional),
        ("pairs", {"nargs": "*", "metavar": "key=value"}),
        ("--goal", {}),
        ("--dataset", {}),
        ("--model", {}),
        ("--profile", {"choices": ["conservative", "balanced"]}),
    )
    add("preflight", "compare the need with this machine", ("project", {}))
    add("rehearse", "measure memory and speed on three real steps", ("project", {}))
    add("train", "train the adapter of a project", ("project", {}))
    add("resume", "continue a stopped training from its last intact checkpoint", ("job", {}))
    add("cancel", "stop a job cleanly", ("job", {}), ("--force", {"action": "store_true"}))
    add("evaluate", "compare base, prompt and adapter on unseen examples", ("target", {"help": "a project or a training job"}))
    add("report", "show an evaluation", ("target", {"help": "a project or an evaluation job"}))
    add(
        "export",
        "export the adapter, reload it and check it",
        ("target", {"help": "a project or a training job"}),
        ("--name", {}),
        ("--output", {"help": "zip file to write"}),
    )
    add(
        "exports",
        "list, show or delete the exports",
        ("action", {"nargs": "?", "choices": ["list", "show", "delete"], "default": "list"}),
        ("target", optional),
    )
    add("import", "import an exported adapter and check it", ("file", {}))
    add("check", "check an export again", ("export", {}))
    add("jobs", "list the jobs", ("--project", {}))
    add("log", "show the journal of a job", ("job", {}))
    return root


_METHODS = {"model": "model_command", "dataset": "dataset_command", "project": "project_command", "exports": "exports_command", "import": "import_"}


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # an old console encoding must not turn a result into a crash
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    options = parser().parse_args(argv)
    command = options.command or "serve"
    session = None
    try:
        session = Session(options)
        return getattr(session, _METHODS.get(command, command))() or 0
    except ForgeError as error:
        print(f"{error.code}: {error.message}" + (f"\n{error.hint}" if error.hint else ""), file=sys.stderr)
        for check in (error.details or {}).get("checks", []) if isinstance(error.details, dict) else []:
            if check["level"] == "error":
                print(f"  - {check['message']} {check['hint']}", file=sys.stderr)
        return ASK if error.code in ("consent_needed", "confirm_budget", "confirm_delete") else 1
    except OSError as error:  # a full disk, a file without permission: the system says it best
        print(f"system_error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
        return 130
    finally:
        if session:
            session.forge.close()
