"""The real stack on a real, tiny Qwen2 network. Slow by nature: every job is a new process."""

import os
import shutil
import time
from pathlib import Path

import pytest

from local_ai_forge import fsio
from local_ai_forge.diagnostic import corpus, prompts, scorer
from local_ai_forge.jobs import checkpoints, protocol
from local_ai_forge.jobs.supervisor import Supervisor
from local_ai_forge.models import architecture, inspect
from local_ai_forge.preflight import recipes
from local_ai_forge.workspace import Workspace

pytestmark = pytest.mark.worker
PLACE = "Scripts/python.exe" if os.name == "nt" else "bin/python"
PYTHON = Path(os.environ.get("LAFORGE_TEST_PYTHON") or Path.home() / ".local-ai-forge" / "envs" / "cpu" / PLACE)
if not PYTHON.is_file():
    pytest.skip("the training environment is not installed (laforge env install cpu)", allow_module_level=True)

CASES = corpus.load()
TRAIN = [c for c in CASES if c["split"] == "train"][::6]
HELD = [c for c in CASES if c["split"] == "validation"][::8]
RECIPE = recipes.validate(
    {**recipes.profile("conservative"), "context": 1024, "accumulation": 2, "max_steps": 6, "save_every": 2, "eval_every": 3, "warmup_steps": 0}
)


def once(tmp_path_factory, name, make):
    """Expensive results are made once per run, even when several test processes share the work."""
    base = tmp_path_factory.getbasetemp()
    root = base.parent if "PYTEST_XDIST_WORKER" in os.environ else base
    done, lock = root / f"{name}.json", protocol.FileLock(root / f"{name}.lock")
    while not lock.acquire():
        time.sleep(0.2)
    try:
        if not done.exists():
            fsio.write_json(done, make())
        return fsio.read_json(done)
    finally:
        lock.release()


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    space = Workspace(tmp_path_factory.mktemp("training") / "home")
    forge = Supervisor(space, grace_seconds=60, python_for=lambda job: str(PYTHON))

    def make():
        spec = {"backend": "transformers", "seed": 1, "steps": 12, "hidden": 64, "layers": 2, "vocabulary": 700, "batch": 4}
        done = forge.wait(forge.submit("make_micro", None, spec, inputs={"train": TRAIN})["id"], 120)
        assert done["state"] == "succeeded", (done["error"], forge.log_tail(done["id"], 3000))
        folder = forge.folder(done["id"]) / "model"
        return {**done, "model": {"path": str(folder), "name": "micro", "fingerprint": inspect.folder(folder)["fingerprint"]}}

    made = once(tmp_path_factory, "micro", make)
    yield forge, made["model"], made
    forge.close()


def submit(forge, model, recipe=None, **spec):
    full = {
        "backend": "transformers",
        "device": "cpu",
        "model": model,
        "dataset": {"fingerprint": "f" * 64},
        "recipe": {**RECIPE, **(recipe or {})},
        "sample_prompts": [c["prompt"] for c in HELD],
        "max_new_tokens": 24,
        **spec,
    }
    return forge.submit(spec.get("kind", "train"), None, full, inputs={"train": TRAIN, "validation": HELD})["id"]


@pytest.fixture(scope="module")
def trained(bench, tmp_path_factory):
    forge, model, _ = bench

    def make():
        done = forge.wait(submit(forge, model), 120)
        assert done["state"] == "succeeded", (done["error"], forge.log_tail(done["id"], 3000))
        return {**done, "adapter": str(forge.folder(done["id"]) / "adapter"), "events": forge.events(done["id"])}

    return once(tmp_path_factory, "trained", make)


def test_micro_model_is_a_complete_safe_model(bench):
    _, model, made = bench
    info = inspect.folder(Path(model["path"]))
    assert info["problems"] == []
    assert info["parameters"] == made["result"]["parameters"] == architecture.total_parameters(architecture.parse(info["config"]))
    assert made["result"]["loss"]["last"] < made["result"]["loss"]["first"]


def test_training_proofs(bench, trained):
    _, model, _ = bench
    result = trained["result"]
    assert result["steps"] == 6 and result["device"] == "cpu"
    proofs = result["proofs"]
    assert proofs["finite_loss"] and proofs["adapter_changed"] and proofs["base_unchanged"] and proofs["saved_equals_trained"]
    assert proofs["learns_answers_only"] and proofs["samples"] == len(HELD)
    assert proofs["gradients"]["finite"] and proofs["gradients"]["largest"] > 0 and proofs["gradients"]["without_signal"] == 0
    assert inspect.folder(Path(model["path"]))["fingerprint"] == model["fingerprint"]
    steps = [e["step"] for e in trained["events"] if e["type"] == "metric"]
    assert steps == [1, 2, 3, 4, 5, 6]
    assert result["memory"]["peak"]["peak_rss"] > 0 and result["seconds_per_step"] > 0


def test_adapter_has_the_size_that_was_announced(bench, trained):
    _, model, _ = bench
    shape = architecture.parse(fsio.read_json(Path(model["path"]) / "config.json"))
    assert trained["result"]["trainable_parameters"] == architecture.lora_parameters(shape, "attention", 8)


def test_nothing_personal_in_the_adapter(bench, trained):
    folder = Path(trained["adapter"])
    assert sorted(p.name for p in folder.iterdir()) == ["adapter_config.json", "adapter_model.safetensors", "samples.json"]
    for name in ("adapter_config.json", "samples.json"):
        text = (folder / name).read_text(encoding="utf-8")
        assert Path.home().name not in text and str(bench[1]["path"]) not in text


def test_evaluation_reloads_the_adapter_and_answers_every_case(bench, trained):
    forge, model, _ = bench
    cases = [c for c in CASES if c["split"] == "test"][:3]
    spec = {
        "backend": "transformers",
        "device": "cpu",
        "model": model,
        "adapter": {"path": trained["adapter"]},
        "contenders": ["base", "prompt", "adapter"],
        "prompts": {"prompt": prompts.engineered(CASES)},
        "max_new_tokens": 24,
    }
    done = forge.wait(forge.submit("evaluate", None, spec, inputs={"cases": cases})["id"], 120)
    assert done["state"] == "succeeded", (done["error"], forge.log_tail(done["id"], 3000))
    assert done["result"]["reload"] == {"identical": len(HELD), "of": len(HELD)}
    for name in spec["contenders"]:
        rows = fsio.read_jsonl(forge.folder(done["id"]) / "output" / f"{name}.jsonl")
        assert [r["id"] for r in rows] == [c["id"] for c in cases]
        assert all(r["tokens"] > 0 and r["seconds"] > 0 for r in rows)
        assert all(isinstance(scorer.score(c, r["text"])["correct"], bool) for c, r in zip(cases, rows, strict=True))


def adapter_hash(job):
    return next(o["sha256"] for o in job["result"]["outputs"] if o["path"].endswith(".safetensors"))


def test_cancelled_then_resumed_equals_never_stopped(bench, trained):
    forge, model, _ = bench
    first = submit(forge, model)
    while not any(e["type"] == "metric" and e["step"] >= 3 for e in forge.events(first)):
        forge.tick()
    forge.cancel(first)
    stopped = forge.wait(first, 90)
    assert stopped["state"] == "cancelled", stopped["error"]
    step = stopped["result"]["stopped_at_step"]
    assert 3 <= step < 6
    checkpoint = checkpoints.latest_valid(forge.folder(first) / "checkpoints")
    assert checkpoint.name == f"checkpoint-{step}"
    resumed = forge.wait(submit(forge, model, resume={"path": str(checkpoint)}), 120)
    assert resumed["state"] == "succeeded", (resumed["error"], forge.log_tail(resumed["id"], 3000))
    assert resumed["result"]["resumed_from_step"] == step
    assert adapter_hash(resumed) == adapter_hash(trained)


def test_killed_worker_leaves_a_checkpoint_that_still_works(bench, trained, tmp_path):
    forge, model, _ = bench
    first = submit(forge, model)
    while not any(e["type"] == "checkpoint" and e["step"] >= 2 for e in forge.events(first)):
        forge.tick()
    protocol.kill_tree(forge.heartbeat(first)["pid"])
    crashed = forge.wait(first, 30)
    assert (crashed["state"], crashed["error"]["code"]) == ("failed", "worker_crashed")
    checkpoint = checkpoints.latest_valid(forge.folder(first) / "checkpoints")
    damaged = tmp_path / "damaged"
    shutil.copytree(checkpoint, damaged)
    (damaged / "optimizer.pt").write_bytes(b"x")
    refused = forge.wait(submit(forge, model, resume={"path": str(damaged)}), 60)
    assert refused["error"]["code"] == "checkpoint_corrupt"
    changed = forge.wait(submit(forge, model, {"rank": 4}, resume={"path": str(checkpoint)}), 60)
    assert changed["error"]["code"] == "recipe_changed"
    resumed = forge.wait(submit(forge, model, resume={"path": str(checkpoint)}), 120)
    assert adapter_hash(resumed) == adapter_hash(trained)


def test_rehearsal_measures_without_keeping_anything(bench):
    forge, model, _ = bench
    job = forge.wait(submit(forge, model, kind="rehearse", rehearsal=True), 120)
    assert job["state"] == "succeeded", (job["error"], forge.log_tail(job["id"], 3000))
    result = job["result"]
    assert result["steps"] == 3 and result["seconds_per_step"] > 0 and result["planned_steps"] == 6
    assert not (forge.folder(job["id"]) / "adapter").exists()
    assert not list((forge.folder(job["id"]) / "checkpoints").glob("checkpoint-*"))


def test_memory_errors_of_pytorch_are_explained():
    """The real library refuses a real allocation, and the graphics card error has the type that we expect."""
    import subprocess

    code = (
        f"import sys; sys.path.insert(0, {str(Path(__file__).resolve().parents[1] / 'src')!r})\n"
        "import torch\nfrom local_ai_forge.worker.main import explain\n"
        "try: torch.empty(1 << 60)\n"
        "except Exception as error: print(explain(error).code)\n"
        "print(explain(torch.OutOfMemoryError('CUDA out of memory')).code)"
    )
    done = subprocess.run([str(PYTHON), "-I", "-c", code], capture_output=True, text=True, timeout=90, check=False)
    assert done.stdout.split() == ["out_of_memory", "out_of_memory"], done.stderr[-800:]


def test_a_failure_after_the_last_step_can_be_repaired(bench, trained):
    """Memory can run out while the adapter is saved and reloaded. Nothing is left to train, and the proofs must survive."""
    forge, model, _ = bench
    last = Path(trained["adapter"]).parent / "checkpoints" / "checkpoint-6"
    done = forge.wait(submit(forge, model, resume={"path": str(last)}), 120)
    assert done["state"] == "succeeded", (done["error"], forge.log_tail(done["id"], 3000))
    assert adapter_hash(done) == adapter_hash(trained)
    assert done["result"]["steps"] == 6 and not [e for e in forge.events(done["id"]) if e["type"] == "metric"]
    assert done["result"]["loss"] == trained["result"]["loss"] and done["result"]["best_validation"] == trained["result"]["best_validation"]
    assert done["result"]["proofs"]["gradients"]["largest"] == trained["result"]["proofs"]["gradients"]["largest"] > 0


def test_hidden_generation_settings_of_a_model_have_no_effect(bench, trained, tmp_path):
    """Qwen2.5 asks for a repetition penalty of 1.1 in its own files, and Transformers would apply it without a word."""
    forge, model, _ = bench
    twin = tmp_path / "twin"
    shutil.copytree(model["path"], twin)
    hidden = {**fsio.read_json(twin / "generation_config.json"), "repetition_penalty": 4.0, "do_sample": True, "temperature": 3.0}
    fsio.write_json(twin / "generation_config.json", hidden)
    spec = {"backend": "transformers", "device": "cpu", "model": {**model, "path": str(twin)}, "adapter": {"path": trained["adapter"]}}
    done = forge.wait(forge.submit("verify", None, spec)["id"], 120)
    assert done["state"] == "succeeded", (done["error"], forge.log_tail(done["id"], 3000))
    assert done["result"]["reload"] == {"identical": len(HELD), "of": len(HELD)}
