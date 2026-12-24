"""The command line, called like a user would."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from local_ai_forge import cli

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def home(tmp_path_factory):
    return tmp_path_factory.mktemp("cli") / "home"


@pytest.fixture
def run(home, capsys):
    def call(*args, code=0):
        found = cli.main(["--home", str(home), *args])
        out = capsys.readouterr()
        assert found == code, out.out + out.err
        return out.out if code == 0 else out.err

    return call


@pytest.fixture(scope="module")
def demo(home):
    """Run as a separate program, to test the real entry point once."""
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONIOENCODING": "cp1252"}  # an old Windows console must not crash it
    done = subprocess.run(
        [sys.executable, "-m", "local_ai_forge", "--home", str(home), "--json", "demo"], capture_output=True, text=True, env=env, timeout=100, check=False
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_demo_prints_the_result_and_its_level_of_evidence(run, demo):
    text = run("report", demo["evaluation_id"])
    assert "SIMULATION" in text and "Base model" in text and "Hand-written rules" in text
    assert json.loads(run("--json", "report", demo["evaluation_id"]))["verdict"] == demo["verdict"]


def test_short_identifiers_are_accepted(run, demo):
    short = demo["project_id"].rsplit("-", 1)[-1][:5]
    assert json.loads(run("--json", "project", "show", short))["id"] == demo["project_id"]
    assert "not_found" in run("project", "show", "zzzzz", code=1)


def test_status_lists_the_machine_and_what_is_missing(run, demo):
    text = run("status")
    assert "Memory" in text and "cpu" in text and "not installed" in text


def test_nothing_is_downloaded_without_consent(run, demo, monkeypatch):
    monkeypatch.setattr("sys.stdin", open(os.devnull, encoding="utf-8"))
    text = run("model", "download", "qwen2.5-0.5b-instruct", code=3)
    assert "1.00 GB" in text and "huggingface.co" in text
    if sys.platform == "darwin":
        assert "system_not_supported" in run("env", "install", "cpu", code=1)
    else:
        assert "0.23 GB" in run("env", "install", "cpu", code=3) or sys.platform != "win32"
    assert not [j for j in json.loads(run("--json", "jobs")) if j["kind"] in ("fetch_model", "create_env")]


def test_import_seal_and_new_project(run, demo, tmp_path):
    source = tmp_path / "qa.csv"
    topics = ["kettle", "bicycle", "harbour", "violin", "orchard", "glacier", "lantern", "compass", "quarry", "theatre"]
    lines = [f"What makes the {topics[i % 10]} special in story {i} about {topics[(i * 3 + 1) % 10]}?,It glows {i}.,{topics[i % 10]}" for i in range(60)]
    source.write_text("question,answer,family\n" + "\n".join(lines), encoding="utf-8")
    made = json.loads(run("--json", "dataset", "import", str(source), "--source", "written for the test", "--license", "CC0-1.0"))
    assert made["blocking"] == []
    assert json.loads(run("--json", "dataset", "seal", made["id"]))["status"] == "sealed"
    project = json.loads(run("--json", "project", "new", "Mine", "--dataset", made["id"], "--model", demo["model_id"]))
    assert "simulation only understands" in run("train", project["id"], code=1).lower()


def test_settings_from_the_command_line(run, demo):
    copy = json.loads(run("--json", "project", "copy", demo["project_id"]))
    changed = json.loads(run("--json", "project", "set", copy["id"], "epochs=3", "learning_rate=1.5"))
    assert (changed["config"]["recipe"]["epochs"], changed["config"]["recipe"]["learning_rate"]) == (3, 1.5)
    assert "epochs" in run("project", "set", copy["id"], "epochs=many", code=1)
    seeded = json.loads(run("--json", "project", "set", copy["id"], "seed=7"))["config"]  # both the recipe and the criteria have a seed
    assert (seeded["recipe"]["seed"], seeded["contract"]["seed"]) == (7, copy["config"]["contract"]["seed"])


def test_train_evaluate_export_step_by_step(run, demo, tmp_path):
    project = json.loads(run("--json", "project", "copy", demo["project_id"]))["id"]
    assert "ready" in run("preflight", project).lower()
    assert "loss" in run("train", project).lower()
    text = run("evaluate", project)
    assert "SIMULATION" in text and "Verdict." in text and "Not measured: prompt" in text
    target = tmp_path / "mine.zip"
    assert "verified" in run("export", project, "--output", str(target)).lower()
    assert target.stat().st_size > 1000
    assert "verified" in run("import", str(target)).lower()
    assert run("jobs").count("succeeded") >= 7


def test_errors_say_what_to_do(run, demo):
    text = run("resume", demo["training_id"], code=1)
    assert "nothing_to_resume" in text and "Traceback" not in text


def test_help_covers_every_command(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    text = capsys.readouterr().out
    for word in (
        "serve",
        "demo",
        "status",
        "env",
        "model",
        "dataset",
        "project",
        "preflight",
        "rehearse",
        "train",
        "resume",
        "cancel",
        "evaluate",
        "report",
        "export",
        "import",
        "check",
        "jobs",
        "log",
    ):
        assert word in text
