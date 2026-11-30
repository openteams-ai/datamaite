"""Import rules between datamaite's building blocks (docs/reference/architecture.md).

Each rule is one test, so a rule's failure names the boundary that was crossed.
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "datamaite"


def _imported_names(path: Path) -> list[tuple[str, str]]:
    """``(module, name)`` for every ``from module import name`` in ``path``."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return [
        (node.module or "", alias.name)
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    ]


def test_convert_uses_only_public_load_and_write() -> None:
    """convert() is load() then write(): it may not reach into their internals (#169)."""
    private = [
        f"{module}.{name}"
        for module, name in _imported_names(SRC / "conversion.py")
        if module in {"datamaite.loaders", "datamaite.writers"} and name.startswith("_")
    ]
    assert private == [], f"conversion.py imports private loader/writer names: {private}"
