"""The simulation is a toy, but nothing in it is faked: every number below comes from a real run."""

import json
import shutil

import pytest

from local_ai_forge import fsio
from local_ai_forge.diagnostic import corpus, scorer
from local_ai_forge.errors import ForgeError
from local_ai_forge.jobs import checkpoints
from local_ai_forge.jobs.supervisor import Supervisor
from local_ai_forge.models import weights
from local_ai_forge.worker import simulation
from local_ai_forge.workspace import Workspace

RECIPE = {"rank": 4, "alpha": 8, "epochs": 8, "learning_rate": 2.0, "seed": 3, "save_every": 40, "eval_every": 40, "keep_checkpoints": 2, "max_steps": 0}


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    space = Workspace(tmp_path_factory.mktemp("sim") / "home")
    folder = space.path("models", "toy")
    simulation.create_model(folder)
    forge = Supervisor(space, grace_seconds=5)
    yield space, forge, folder
    forge.close()


def inputs():
    cases = corpus.load()
    return {name: [c for c in cases if c["split"] == name] for name in ("train", "validation")}


def train(forge, folder, recipe=None, **spec):
    prompts = [c["prompt"] for c in inputs()["validation"][:3]]
    full = {"backend": "simulation", "model": {"path": str(folder)}, "recipe": {**RECIPE, **(recipe or {})}, "sample_prompts": prompts, **spec}
    return forge.submit("train", None, full, inputs=inputs())["id"]


@pytest.fixture(scope="module")
def trained(bench):
    _, forge, folder = bench
    before = fsio.tree_manifest(folder)
    done = forge.wait(train(forge, folder), 60)
    assert done["state"] == "succeeded", done["error"]
    return done, before


def test_training_learns_and_leaves_the_base_untouched(bench, trained):
    _, forge, folder = bench
    done, before = trained
    losses = [e["loss"] for e in forge.events(done["id"]) if e["type"] == "metric" and "loss" in e]
    assert len(losses) > 20
    assert sum(losses[-5:]) / 5 < 0.5 * sum(losses[:5]) / 5
    assert fsio.tree_manifest(folder) == before
    proofs = done["result"]["proofs"]
    assert proofs["finite_loss"] and proofs["gradients"]["finite"] and proofs["adapter_changed"] and proofs["base_unchanged"]


def test_adapter_is_a_real_low_rank_safetensors_file(bench, trained):
    _, forge, _ = bench
    done, _ = trained
    info = weights.summary([forge.folder(done["id"]) / "adapter" / "adapter_model.safetensors"])
    assert sorted(info["shapes"].values()) == sorted([[4, simulation.FEATURES], [8, 4]])


def test_same_seed_gives_the_same_adapter(bench, trained):
    _, forge, folder = bench
    done, _ = trained
    again = forge.wait(train(forge, folder), 60)
    assert adapter_hash(again) == adapter_hash(done)


def adapter_hash(job):
    return next(o["sha256"] for o in job["result"]["outputs"] if o["path"].endswith(".safetensors"))


def test_cancelled_then_resumed_equals_never_stopped(bench):
    _, forge, folder = bench
    long = {"epochs": 40, "save_every": 1000}
    first = train(forge, folder, long)
    while not any(e["type"] == "metric" and e["step"] > 50 for e in forge.events(first)):
        forge.tick()
    forge.cancel(first)
    stopped = forge.wait(first, 60)
    assert stopped["state"] == "cancelled"
    step = stopped["result"]["stopped_at_step"]
    checkpoint = checkpoints.latest_valid(forge.folder(first) / "checkpoints")
    assert checkpoint.name == f"step-{step:06d}"
    straight, resumed = train(forge, folder, long), train(forge, folder, long, resume={"path": str(checkpoint)})
    straight, resumed = forge.wait(straight, 60), forge.wait(resumed, 60)
    assert resumed["result"]["resumed_from_step"] == step
    assert adapter_hash(straight) == adapter_hash(resumed)


@pytest.mark.parametrize(("damage", "code"), [("flip", "checkpoint_corrupt"), ("unsealed", "checkpoint_incomplete")])
def test_a_damaged_checkpoint_is_refused(bench, trained, tmp_path, damage, code):
    _, forge, folder = bench
    copy = tmp_path / "step"
    shutil.copytree(checkpoints.latest_valid(forge.folder(trained[0]["id"]) / "checkpoints"), copy)
    if damage == "unsealed":
        (copy / "checkpoint.json").unlink()
    else:
        data = bytearray((copy / "adapter_model.safetensors").read_bytes())
        data[-1] ^= 1
        (copy / "adapter_model.safetensors").write_bytes(data)
    job = forge.wait(train(forge, folder, resume={"path": str(copy)}), 60)
    assert (job["state"], job["error"]["code"]) == ("failed", code)


def test_old_checkpoints_are_removed_but_the_last_ones_stay(bench, trained):
    _, forge, _ = bench
    done, _ = trained
    kept = sorted(p.name for p in (forge.folder(done["id"]) / "checkpoints").iterdir())
    assert len(kept) == 2


def test_evaluation_writes_one_readable_answer_per_case(bench, trained):
    _, forge, folder = bench
    done, _ = trained
    cases = [c for c in corpus.load() if c["split"] in ("test", "ood")]
    adapter = str(forge.folder(done["id"]) / "adapter")
    spec = {"backend": "simulation", "model": {"path": str(folder)}, "adapter": {"path": adapter}, "contenders": ["base", "adapter"]}
    job = forge.wait(forge.submit("evaluate", None, spec, inputs={"cases": cases})["id"], 60)
    assert job["state"] == "succeeded", job["error"]
    right = {}
    for name in ("base", "adapter"):
        rows = fsio.read_jsonl(forge.folder(job["id"]) / "output" / f"{name}.jsonl")
        assert [r["id"] for r in rows] == [c["id"] for c in cases]
        assert all(r["seconds"] >= 0 for r in rows)
        scores = [scorer.score(c, r["text"]) for c, r in zip(cases, rows, strict=True)]
        assert all(s["schema_valid"] for s in scores)
        right[name] = sum(s["correct"] for c, s in zip(cases, scores, strict=True) if c["split"] == "test")
    assert right["adapter"] > right["base"]
    assert job["result"]["reload"] == {"identical": 3, "of": 3}


def test_simulation_refuses_data_it_does_not_understand(bench):
    _, forge, folder = bench
    row = {"id": "a", "group": "a", "label": None, "prompt": [{"role": "user", "content": "hi"}], "completion": "hello"}
    spec = {"backend": "simulation", "model": {"path": str(folder)}, "recipe": RECIPE}
    job = forge.wait(forge.submit("train", None, spec, inputs={"train": [row], "validation": []})["id"], 30)
    assert job["error"]["code"] == "simulation_only_for_diagnostic"


def test_writer_and_reader_agree(tmp_path):
    simulation.save_tensors(tmp_path / "x.safetensors", {"a": ([2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])})
    assert simulation.load_tensors(tmp_path / "x.safetensors", {"a": [2, 3]}) == {"a": ([2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])}
    assert json.loads((tmp_path / "x.safetensors").read_bytes()[8:].split(b"}}")[0] + b"}}")["a"]["dtype"] == "F32"
    (tmp_path / "bad.safetensors").write_bytes(b"1234")
    with pytest.raises(ForgeError):
        simulation.load_tensors(tmp_path / "bad.safetensors", {"a": [2, 3]})


def test_a_failure_after_the_last_step_can_be_repaired(bench, trained):
    _, forge, folder = bench
    done, _ = trained
    last = checkpoints.latest_valid(forge.folder(done["id"]) / "checkpoints")
    again = forge.wait(train(forge, folder, resume={"path": str(last)}), 60)
    assert again["state"] == "succeeded", again["error"]
    assert again["result"]["steps"] == done["result"]["steps"] == again["result"]["resumed_from_step"]
    assert again["result"]["loss"] == done["result"]["loss"] and again["result"]["proofs"] == done["result"]["proofs"]
