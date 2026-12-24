"""List every code that the application can show, by group. The translation test uses the same function."""

from __future__ import annotations

import ast
import json
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "src" / "local_ai_forge"


def _texts(node: ast.AST) -> list[str]:
    """Every constant text an expression can give: "a" if x else "b"."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.IfExp):
        return _texts(node.body) + _texts(node.orelse)
    return []


def codes() -> dict[str, dict[str, str]]:
    """group -> code -> the English message of the source, for the translator."""
    found: dict[str, dict[str, str]] = {"errors": {}, "checks": {}, "problems": {}, "warnings": {}, "issues": {}, "phase": {}}
    for path in SOURCE.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            message = " | ".join(ast.unparse(a) for a in node.args[1:3])
            first = _texts(node.args[0])
            if name in ("ForgeError", "_refuse"):
                found["errors"] |= dict.fromkeys(first, message)
            elif name == "problem":
                found["problems"] |= dict.fromkeys(first, message)
            elif name == "warn":
                found["warnings"] |= dict.fromkeys(first, message)
            elif name == "issue":
                found["issues"] |= dict.fromkeys(first, message)
            elif name == "phase":
                found["phase"] |= dict.fromkeys(first, "")
            elif name == "add" and path.name == "check.py" and len(node.args) > 2:
                levels = _texts(node.args[1])
                found["checks"] |= {f"{code}_{level}": message for code in first for level in levels}
    for code in ("not_found", "invalid_bundle", "unsafe_path", "invalid_weights"):  # built by helper functions
        found["errors"].setdefault(code, "")
    for code in ("accelerator_memory", "memory", "commit_memory", "disk"):  # levels chosen by comparison
        found["checks"] |= {f"{code}_{level}": "" for level in ("ok", "warning", "error")}
    found["phase"] |= dict.fromkeys(["starting", "generating_base", "generating_prompt", "generating_adapter"], "")
    return {group: dict(sorted(items.items())) for group, items in found.items()}


if __name__ == "__main__":
    print(json.dumps(codes(), indent=1, ensure_ascii=False))
