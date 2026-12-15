"""Annotation-file validation checks for HMIE/Scale datasets."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from datamaite._formats.hmie.annotation_io import parse_scale_annotation
from datamaite._formats.hmie.schema import KNOWN_SCALE_STATUSES, ScaleAnnotation, TrackAnnotation
from datamaite._types import Finding, Severity


def check_annotation_schema(
    annotation_path: Path,
) -> tuple[list[Finding], ScaleAnnotation | None, Counter[str]]:
    """Validate a Scale annotation JSON file against the expected schema.

    Returns findings, the parsed annotation (if successful), and a
    label histogram (Counter of track labels seen in this file). The
    histogram is always returned, even on schema failure; callers that
    don't care can discard it.
    """
    label_counter: Counter[str] = Counter()

    findings, annotation = parse_scale_annotation(annotation_path)
    if annotation is None:
        return findings, None, label_counter

    _check_annotation_metadata(annotation, annotation_path, findings)
    _check_annotation_tracks(annotation, annotation_path, findings, label_counter)

    return findings, annotation, label_counter


def _check_annotation_metadata(
    annotation: ScaleAnnotation,
    path: Path,
    findings: list[Finding],
) -> None:
    """Check top-level metadata values against Scale spec requirements."""
    # Scale spec: status is required, must be completed/pending/canceled
    if not annotation.status:
        findings.append(
            Finding(
                severity=Severity.WARNING,
                path=path,
                check="annotation_missing_status",
                message="Missing status field (Scale spec: required)",
            )
        )
    elif annotation.status not in KNOWN_SCALE_STATUSES:
        findings.append(
            Finding(
                severity=Severity.WARNING,
                path=path,
                check="annotation_status",
                message=f"Unexpected status: {annotation.status}",
            )
        )

    if len(annotation.response.annotations) == 0:
        findings.append(
            Finding(
                severity=Severity.WARNING,
                path=path,
                check="annotation_empty",
                message="Annotation file has no tracks",
            )
        )

    # Scale spec: params.annotation_frame_rate is required for frame mapping
    if annotation.params is None or annotation.params.annotation_frame_rate is None:
        findings.append(
            Finding(
                severity=Severity.ERROR,
                path=path,
                check="annotation_missing_afr",
                message="Missing params.annotation_frame_rate (required by Scale spec for frame mapping)",
            )
        )

    # Scale spec: params.videoMetadata.video.fps is required for frame mapping
    if annotation.video_fps is None:
        findings.append(
            Finding(
                severity=Severity.ERROR,
                path=path,
                check="annotation_missing_fps",
                message="Missing params.videoMetadata.video.fps (required by Scale spec for frame mapping)",
            )
        )


def _check_annotation_tracks(
    annotation: ScaleAnnotation,
    path: Path,
    findings: list[Finding],
    label_counter: Counter[str],
) -> None:
    """Check per-track annotation values and populate the label histogram.

    Note: geometry validity is enforced by Pydantic's Literal type on
    TrackAnnotation.geometry, so by the time a track reaches here it
    already has a valid value. Bad geometries fail schema validation
    up in check_annotation_schema().
    """
    for track_id, track in annotation.response.annotations.items():
        _check_track_label(track_id, track, path, findings, label_counter)

        if len(track.frames) == 0:
            findings.append(
                Finding(
                    severity=Severity.WARNING,
                    path=path,
                    check="annotation_empty_track",
                    message=f"Track {track_id}: has 0 frames",
                )
            )
            continue

        keys = [f.key for f in track.frames]
        if keys != sorted(keys):
            findings.append(
                Finding(
                    severity=Severity.WARNING,
                    path=path,
                    check="annotation_key_order",
                    message=f"Track {track_id}: frame keys are not monotonically increasing",
                )
            )

        if track.geometry == "box":
            _check_box_track_coordinates(track_id, track, path, findings)
        else:
            # Polygon/line/point/cuboid/ellipse are valid Scale geometries
            # at the JSON/schema level, but the HMIE validator only
            # implements deep checks for 'box' today. Emit a loud WARNING
            # so users know their non-box tracks were parsed but NOT
            # validated internally -- dataset still passes, gap is visible.
            findings.append(
                Finding(
                    severity=Severity.WARNING,
                    path=path,
                    check="annotation_geometry_pending_support",
                    message=(
                        f"Track {track_id}: geometry '{track.geometry}' is a valid Scale "
                        "type but deep validation is not yet implemented (HMIE validator "
                        "currently checks 'box' only). Non-box data passed through "
                        "unchecked -- coming soon."
                    ),
                )
            )


def _check_track_label(
    track_id: str,
    track: TrackAnnotation,
    path: Path,
    findings: list[Finding],
    label_counter: Counter[str],
) -> None:
    """Validate a track's label and contribute to the label histogram.

    Empty or whitespace-only labels are ERRORs (for a 60K-dataset buy,
    label noise is the #1 cause of downstream model confusion).
    All labels -- valid or not -- are added to the histogram so callers
    can spot taxonomy drift, casing inconsistencies, and outliers.
    """
    raw_label = track.label if track.label is not None else ""
    normalized = raw_label.strip()

    if not normalized:
        findings.append(
            Finding(
                severity=Severity.ERROR,
                path=path,
                check="annotation_label_empty",
                message=f"Track {track_id}: label is empty or whitespace-only",
            )
        )
        label_counter["<empty>"] += 1
    else:
        label_counter[normalized] += 1


def _check_box_track_coordinates(
    track_id: str,
    track: TrackAnnotation,
    path: Path,
    findings: list[Finding],
) -> None:
    """Aggregate per-track counts of zero-area and negative-coord bboxes.

    Only called for ``geometry == "box"`` tracks. Schema allows
    missing box fields (for non-box geometries); a box track with
    missing fields is a data-quality issue — count and flag separately
    so zero-area / negative counts don't mask the real root cause.
    """
    zero_area_count = 0
    negative_coord_count = 0
    missing_fields_count = 0
    for frame in track.frames:
        if frame.left is None or frame.top is None or frame.width is None or frame.height is None:
            missing_fields_count += 1
            continue
        if frame.width <= 0 or frame.height <= 0:
            zero_area_count += 1
        if frame.left < 0 or frame.top < 0:
            negative_coord_count += 1

    total = len(track.frames)
    if missing_fields_count > 0:
        findings.append(
            Finding(
                severity=Severity.ERROR,
                path=path,
                check="annotation_box_missing_fields",
                message=(
                    f"Track {track_id}: {missing_fields_count}/{total} frames "
                    f"missing one or more box fields (left/top/width/height) "
                    f"despite geometry='box'"
                ),
            )
        )
    if zero_area_count > 0:
        findings.append(
            Finding(
                severity=Severity.WARNING,
                path=path,
                check="annotation_bbox_size",
                message=f"Track {track_id}: {zero_area_count}/{total} frames have zero-area bbox",
            )
        )
    if negative_coord_count > 0:
        findings.append(
            Finding(
                severity=Severity.WARNING,
                path=path,
                check="annotation_bbox_negative",
                message=(f"Track {track_id}: {negative_coord_count}/{total} frames have negative left/top coordinates"),
            )
        )
