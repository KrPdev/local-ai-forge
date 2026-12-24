"""Promises about the repository itself."""

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "local_ai_forge"
TEXT = {".py", ".md", ".txt", ".json", ".jsonl", ".toml", ".in", ".js", ".css", ".html", ".ps1", ".cmd", ".sh", ".svg", ".yml"}
SKIP = {".venv", ".git", ".claude", "__pycache__", ".pytest_cache", ".ruff_cache", "dist"}


def files():
    for path in ROOT.rglob("*"):
        if path.is_file() and path.suffix in TEXT and not SKIP & set(path.relative_to(ROOT).parts):
            yield path


def test_no_personal_path_or_address_in_the_repository():
    pattern = re.compile(r"[A-Za-z]:[/\\]+Users[/\\]+(?!<|you\b|YOU\b)\w+|/home/(?!<|you\b|user\b)\w+/|[\w.+-]+@(gmail|outlook|hotmail|yahoo)\.", re.I)
    found = [f"{p.relative_to(ROOT)}: {m[0]}" for p in files() if p != Path(__file__) for m in [pattern.search(p.read_text(encoding="utf-8"))] if m]
    assert found == []


def test_application_modules_only_import_the_standard_library():
    """The training stack is allowed in worker modules, and only inside functions."""
    heavy = {"torch", "transformers", "peft", "trl", "datasets", "numpy", "accelerate", "tokenizers", "safetensors", "bitsandbytes"}
    for path in SOURCE.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        inside = path.is_relative_to(SOURCE / "worker")
        for node in tree.body if inside else ast.walk(tree):
            names = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
                if isinstance(node, ast.ImportFrom) and not node.level
                else []
            )
            assert not {n.split(".")[0] for n in names} & heavy, path.name


def test_no_shell_and_no_unsafe_loading():
    for path in SOURCE.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "shell=True" not in text and "os.system" not in text, path.name
        assert not re.search(r"\b(pickle|marshal|shelve)\b\.|(?<!\.)\beval\(|(?<!\.)\bexec\(|trust_remote_code=True", text), path.name


def test_the_linux_launcher_can_be_started_from_a_clone():
    """The right to run is stored by Git, not by Windows: without it, `./start.sh` is refused after a clone."""
    import shutil
    import subprocess

    if not (ROOT / ".git").exists() or not shutil.which("git"):
        pytest.skip("not a Git clone")
    listed = subprocess.run(["git", "-c", "safe.directory=*", "ls-files", "-s", "start.sh"], cwd=ROOT, capture_output=True, text=True, check=True)
    assert listed.stdout.startswith("100755")
