"""Import-boundary rules for ``src/datamaite``, checked on the source with :mod:`ast`.

Each rule is one test function. Add a rule by adding a function; the helpers
below scan modules for the imports a rule forbids.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable
from pathlib import Path

_PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "src" / "datamaite"


def _modules(*, exclude: Iterable[str] = ()) -> list[Path]:
    """Every module under ``src/datamaite`` outside the ``exclude`` subpackages."""
    excluded = [_PACKAGE_ROOT / name for name in exclude]
    return sorted(
        path for path in _PACKAGE_ROOT.rglob("*.py") if not any(path.is_relative_to(root) for root in excluded)
    )


def _imported_top_level_names(tree: ast.AST) -> Iterable[tuple[int, str]]:
    """``(line, top-level module)`` for each import: statements, ``__import__`` and ``import_module`` calls."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and node.module is not None and node.level == 0:
            yield node.lineno, node.module.split(".")[0]
        elif isinstance(node, ast.Call) and node.args:
            func = node.func
            name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None
            first = node.args[0]
            if (
                name in {"__import__", "import_module"}
                and isinstance(first, ast.Constant)
                and isinstance(first.value, str)
            ):
                yield node.lineno, first.value.split(".")[0]


def _forbidden_imports(source: str, forbidden: frozenset[str], *, filename: str) -> list[str]:
    tree = ast.parse(source, filename=filename)
    return [
        f"{filename}:{line}: imports {module}"
        for line, module in _imported_top_level_names(tree)
        if module in forbidden
    ]


def _scan(paths: Iterable[Path], forbidden: frozenset[str]) -> list[str]:
    findings: list[str] = []
    for path in paths:
        findings.extend(_forbidden_imports(path.read_text(encoding="utf-8"), forbidden, filename=str(path)))
    return findings


# --- Rule: convert() uses only public load() and write() (#169) --------------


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
        for module, name in _imported_names(_PACKAGE_ROOT / "conversion.py")
        if module in {"datamaite.loaders", "datamaite.writers"} and name.startswith("_")
    ]
    assert private == [], f"conversion.py imports private loader/writer names: {private}"


# --- Rule: only the default decoders import a decoding library (#170) ---------

_DECODING_LIBRARIES = frozenset({"cv2", "av", "tifffile", "PIL"})
_DECODERS_PACKAGE = "_decoders"


def test_only_decoders_import_decoding_libraries() -> None:
    """Formats, validation, I/O and the MAITE views decode through ``datamaite._decoders``."""
    paths = _modules(exclude=[_DECODERS_PACKAGE])
    assert any(path.is_relative_to(_PACKAGE_ROOT / "_formats") for path in paths)
    assert _PACKAGE_ROOT / "_io.py" in paths
    assert _PACKAGE_ROOT / "maite" / "_image.py" in paths
    findings = _scan(paths, _DECODING_LIBRARIES)
    assert not findings, "decode through datamaite._decoders instead:\n" + "\n".join(findings)


def test_decoders_package_is_where_decoding_libraries_are_imported() -> None:
    """The rule above is not vacuous: the scanner sees the decoders' own imports."""
    decoders = sorted((_PACKAGE_ROOT / _DECODERS_PACKAGE).rglob("*.py"))
    imported = {line.rsplit(" ", 1)[-1] for line in _scan(decoders, _DECODING_LIBRARIES)}
    assert imported == {"cv2", "av", "tifffile"}


def test_import_scanner_catches_every_import_form() -> None:
    source = """
import cv2
import av.logging as av_logging
from tifffile import TiffFile
from PIL import Image
__import__("cv2")
importlib.import_module("av")
from . import av
from .cv2 import thing
import numpy
"""
    findings = _forbidden_imports(source, _DECODING_LIBRARIES, filename="fixture.py")
    assert sorted(finding.rsplit(" ", 1)[-1] for finding in findings) == ["PIL", "av", "av", "cv2", "cv2", "tifffile"]


# --- Rule: the HMIE loader does not import validation code (#168) -------------

# Loader and validator share discovery and annotation parsing through neutral
# modules (discovery, annotation_io); the loader never reaches into the checks.
_HMIE_LOADER_FORBIDDEN_MODULES = (
    "datamaite.validation",
    "datamaite._formats.hmie.annotation_checks",
    "datamaite._formats.hmie.consistency_checks",
    "datamaite._formats.hmie.categories",
    "datamaite._formats.hmie.validator",
    "datamaite._formats.hmie.video_checks",
)


def _imported_modules(path: Path) -> set[str]:
    """Every module ``path`` imports, including ``from pkg import submodule`` as ``pkg.submodule``."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            found.add(node.module)
            found.update(f"{node.module}.{alias.name}" for alias in node.names)
    return found


def test_hmie_loader_does_not_import_validation_code() -> None:
    imported = _imported_modules(_PACKAGE_ROOT / "_formats" / "hmie" / "loader.py")
    violations = sorted(
        module
        for module in imported
        if any(
            module == forbidden or module.startswith(f"{forbidden}.") for forbidden in _HMIE_LOADER_FORBIDDEN_MODULES
        )
    )
    assert not violations, f"HMIE loader imports validation code: {violations}"
