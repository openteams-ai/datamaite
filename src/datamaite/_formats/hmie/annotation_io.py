"""Reading and parsing HMIE/Scale annotation JSON.

Neutral ground shared by the HMIE loader and the HMIE validator: read the
file (size limit, duplicate-key detection, top-level object check), wrap
the unwrapped track-dict form in the Scale envelope, and parse it into a
:class:`ScaleAnnotation`. Semantic checks on the parsed annotation live in
:mod:`datamaite._formats.hmie.annotation_checks`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from datamaite._formats.hmie.schema import ScaleAnnotation
from datamaite._types import Finding, Severity

logger = logging.getLogger(__name__)


# Annotation files larger than this are refused to avoid OOM on pathological
# or misplaced binary blobs. 100 MB is generous for any real Scale JSON.
_MAX_ANNOTATION_BYTES = 100 * 1024 * 1024  # 100 MB


def _read_annotation_json(
    annotation_path: Path,
    findings: list[Finding],
) -> dict[str, Any] | None:
    """Read and parse an annotation JSON file with size and duplicate-key checks.

    Returns the parsed dict on success, or None if the file cannot be
    read/parsed (findings are appended in-place).
    """
    try:
        file_size = annotation_path.stat().st_size
    except OSError as e:
        findings.append(
            Finding(
                severity=Severity.ERROR,
                path=annotation_path,
                check="annotation_readable",
                message=f"Cannot stat file: {e}",
            )
        )
        return None

    if file_size > _MAX_ANNOTATION_BYTES:
        size_mb = file_size / 1024 / 1024
        limit_mb = _MAX_ANNOTATION_BYTES / 1024 / 1024
        findings.append(
            Finding(
                severity=Severity.ERROR,
                path=annotation_path,
                check="annotation_too_large",
                message=f"File is {size_mb:.0f} MB, exceeds {limit_mb:.0f} MB limit",
            )
        )
        return None

    try:
        raw = annotation_path.read_text(encoding="utf-8")
    except OSError as e:
        findings.append(
            Finding(
                severity=Severity.ERROR,
                path=annotation_path,
                check="annotation_readable",
                message=f"Cannot read file: {e}",
            )
        )
        return None

    # Parse JSON with a hook that detects duplicate keys. Python's default
    # json.loads silently keeps the last value for duplicate keys, which
    # means duplicate track UUIDs (the most common Scale labeling bug)
    # would disappear before we could validate them. The hook records any
    # duplicate key seen during parsing; we emit a finding afterwards.
    duplicate_keys: list[str] = []

    def _detect_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        seen: dict[str, Any] = {}
        for key, value in pairs:
            if key in seen:
                duplicate_keys.append(key)
            seen[key] = value
        return seen

    try:
        data: Any = json.loads(raw, object_pairs_hook=_detect_duplicate_keys)
    except json.JSONDecodeError as e:
        findings.append(
            Finding(
                severity=Severity.ERROR,
                path=annotation_path,
                check="annotation_json",
                message=f"Invalid JSON: {e}",
            )
        )
        return None

    # json.loads accepts any JSON value, but every downstream step
    # (duplicate-key detection, unwrapped-format probe, pydantic schema)
    # assumes a top-level object. Non-object roots (null, list, scalar)
    # were previously silent passes (null) or crashes (list/scalar).
    if not isinstance(data, dict):
        actual = type(data).__name__ if data is not None else "null"
        findings.append(
            Finding(
                severity=Severity.ERROR,
                path=annotation_path,
                check="annotation_schema",
                message=f"Top-level JSON must be an object; got {actual}",
            )
        )
        return None

    if duplicate_keys:
        findings.append(
            Finding(
                severity=Severity.ERROR,
                path=annotation_path,
                check="annotation_duplicate_keys",
                message=(
                    f"JSON contains {len(duplicate_keys)} duplicate key(s) "
                    f"(first: {duplicate_keys[0]!r}); data was silently collapsed"
                ),
            )
        )

    return data


def parse_scale_annotation(annotation_path: Path) -> tuple[list[Finding], ScaleAnnotation | None]:
    """Read and parse a Scale annotation JSON file.

    Returns the findings raised while reading and parsing (unreadable or
    oversized file, invalid JSON, duplicate keys, unwrapped format, schema
    errors) and the parsed annotation, or ``None`` when the file could not
    be parsed. No semantic checks are run on the parsed annotation.
    """
    findings: list[Finding] = []

    data = _read_annotation_json(annotation_path, findings)
    if data is None:
        return findings, None

    # Detect unwrapped annotations: Scale sometimes delivers just the
    # response.annotations dict (top-level keys are track UUIDs mapping
    # to objects with label/geometry/frames) without the task_id/response
    # envelope. Wrap it so the schema validator can process it.
    if _is_unwrapped_annotations(data):
        logger.debug("Unwrapped annotation format detected: %s", annotation_path.name)
        findings.append(
            Finding(
                severity=Severity.WARNING,
                path=annotation_path,
                check="annotation_unwrapped",
                message=(
                    "Unwrapped annotation format: file contains raw track data without "
                    "the Scale task envelope (task_id, params, status). Frame-mapping "
                    "metadata (AFR, FPS) is missing. A full-envelope export may exist "
                    "alongside this file."
                ),
            )
        )
        data = _wrap_annotations(data, annotation_path)

    try:
        annotation = ScaleAnnotation.model_validate(data)
    except ValidationError as e:
        for err in e.errors():
            loc = ".".join(str(x) for x in err["loc"])
            findings.append(
                Finding(
                    severity=Severity.ERROR,
                    path=annotation_path,
                    check="annotation_schema",
                    message=f"{loc}: {err['msg']}",
                )
            )
        return findings, None

    return findings, annotation


def _is_unwrapped_annotations(data: dict[str, Any]) -> bool:
    """Detect if data is a raw annotations dict (no task_id/response envelope).

    Unwrapped format: top-level keys are track UUIDs mapping to dicts
    with ``label``, ``geometry``, and ``frames`` keys. We check the first
    value to decide.
    """
    if "task_id" in data or "response" in data:
        return False
    if not data:
        return False
    first_value = next(iter(data.values()))
    return (
        isinstance(first_value, dict)
        and "label" in first_value
        and "geometry" in first_value
        and "frames" in first_value
    )


def _wrap_annotations(data: dict[str, Any], path: Path) -> dict[str, Any]:
    """Wrap a raw annotations dict into the expected Scale envelope."""
    return {
        "task_id": f"unwrapped-{path.stem}",
        "response": {"annotations": data},
    }
