"""MAITE object-detection surface for :class:`ObjectDetectionDataset`.

The OD analogue of :mod:`datamaite.maite._mot`: turns one
:class:`~datamaite.records.ImageObjectDetectionSample` into the MAITE
object-detection item ``(image, ObjectDetectionTarget, DatumMetadata)``.

* image -- decoded ``(C, H, W)`` array (MAITE input shape semantics); ``C``
  and the dtype follow the dataset's ``image_color_mode`` (3 and ``uint8`` by
  default).
* target -- boxes in ``(x0, y0, x1, y1)`` (MAITE OD convention), integer labels
  (the source ``category_id``, matching ``DatasetMetadata.index2label``), and
  scores (``1.0`` for ground-truth annotations, or the stored confidence).
* metadata -- at least ``id``; plus ``height``/``width`` when known.

``numpy`` is a module-level dependency here (like :mod:`datamaite.maite._mot`);
the image decoder (OpenCV) is imported lazily per decode. The module itself is
only imported from ``ObjectDetectionDataset.__getitem__``, so ``import
datamaite`` / loading / validating never pulls either.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import Any, cast

import numpy as np
from typing_extensions import NotRequired, TypedDict

from datamaite.geometry import to_xyxy
from datamaite.maite._common import EMPTY_BOXES, EMPTY_LABELS, EMPTY_SCORES
from datamaite.maite._image import decode_image
from datamaite.records import ImageObjectDetectionSample, ObjectDetectionAnnotation


class OdDatumMetadata(TypedDict, extra_items=Any):
    """OD datum metadata: MAITE ``DatumMetadata`` plus the keys datamaite always sets.

    ``id``/``height``/``width`` are always present; ``file_name`` when the
    source has one. Format passthrough keys (COCO ``license``/``coco_url``,
    VisDrone ``occlusion``, ...) and per-box lists (attributes, COCO
    ``iscrowd``/``area``) vary by format, so they are not declared;
    ``extra_items=Any`` (PEP 728) lets type checkers read them as ``Any``
    instead of rejecting them. Assignable to MAITE's ``DatumMetadata`` (a
    structural TypedDict with only ``id`` required).
    """

    id: int | str
    height: int
    width: int
    file_name: NotRequired[str]


@dataclass(frozen=True)
class ObjectDetectionTarget:
    """MAITE-conformant OD target: boxes (N,4) xyxy, labels (N,), scores (N,).

    ``labels`` carries the source ``category_id`` (matching
    ``DatasetMetadata.index2label``); ``-1`` is the sentinel for annotations
    with no usable integer category and is deliberately absent from
    ``index2label``.
    """

    boxes: np.ndarray
    labels: np.ndarray
    scores: np.ndarray


def _label(category_id: object) -> int:
    # Any integral id counts (NumPy and pandas ids such as np.int64 are not
    # ``int``); bool is integral too, but a stray True must not collapse into
    # label 1.
    if isinstance(category_id, Integral) and not isinstance(category_id, bool):
        return int(category_id)
    return -1


def _target(sample: ImageObjectDetectionSample) -> ObjectDetectionTarget:
    dets = sample.detections
    if not dets:
        return ObjectDetectionTarget(EMPTY_BOXES, EMPTY_LABELS, EMPTY_SCORES)
    boxes = np.array([to_xyxy(d.bbox) for d in dets], dtype=np.float32)
    labels = np.array([_label(d.category_id) for d in dets], dtype=np.int64)
    scores = np.array([1.0 if d.score is None else d.score for d in dets], dtype=np.float32)
    return ObjectDetectionTarget(boxes, labels, scores)


def _detection_attributes(dets: Sequence[ObjectDetectionAnnotation]) -> dict[str, list[Any]]:
    """Per-box source attributes as flat lists index-aligned to ``target.boxes``.

    One list per attribute key seen across the sample's detections; box ``i``
    contributes ``dets[i].attributes.get(key)`` (``None`` when that box omits the
    key). dataeval expands a list-valued datum-metadata key into a per-detection
    bias factor, so VisDrone ``truncation``/``occlusion``/``visdrone_score`` and
    other attributes become per-object factors. Empty when no detection carries
    attributes, so a format with none adds nothing to the datum metadata.
    """
    keys = sorted({k for d in dets for k in d.attributes})
    return {key: [d.attributes.get(key) for d in dets] for key in keys}


def _crowd_and_area(dets: Sequence[ObjectDetectionAnnotation]) -> dict[str, list[Any]]:
    """COCO ``iscrowd`` and ``area`` as flat lists index-aligned to ``target.boxes``.

    Skipped when no box has a source ``area`` or is a crowd region, so a format
    with neither (YOLO, VisDrone) adds nothing. If it is present in any box,
    ``iscrowd`` will have a value propagated for every box. ``area`` is the source's
    value (COCO: the segmentation area, not the box's) and is listed only when every
    box has one.
    """
    if not any(d.iscrowd or d.area is not None for d in dets):
        return {}
    fields: dict[str, list[Any]] = {"iscrowd": [d.iscrowd for d in dets]}
    if all(d.area is not None for d in dets):
        fields["area"] = [d.area for d in dets]
    return fields


def od_input(
    sample: ImageObjectDetectionSample,
    *,
    storage_options: Mapping[str, Any] | None = None,
    color_mode: str = "rgb",
) -> np.ndarray:
    """Decode one OD sample to its MAITE input array (``(C, H, W)``; see ``decode_image``)."""
    return decode_image(
        sample,
        task_name="ObjectDetectionDataset",
        extra="od",
        storage_options=storage_options,
        color_mode=color_mode,
    )


def od_target(sample: ImageObjectDetectionSample) -> ObjectDetectionTarget:
    """Build one OD sample's MAITE target (no image decode required)."""
    return _target(sample)


def od_metadata(
    sample: ImageObjectDetectionSample,
    image: np.ndarray | None = None,
    *,
    dimensions: tuple[int, int] | None = None,
    storage_options: Mapping[str, Any] | None = None,
    color_mode: str = "rgb",
) -> OdDatumMetadata:
    """Build one OD sample's MAITE datum metadata.

    The source-preserving per-image passthrough (``sample.metadata`` -- e.g. COCO
    ``images[]`` extras such as ``license``/``date_captured``/``flickr_url``/
    ``coco_url``; YOLO/VisDrone provenance) is surfaced as flat datum-metadata
    keys so MAITE metadata consumers can see them. The authoritative typed keys
    (``id``/``height``/``width``) and ``file_name`` are written last so they
    always win over any same-named passthrough key.

    The image is decoded only when ``height``/``width`` are not stored on the
    sample. When ``build_od_item`` has already decoded the image it is passed in
    via ``image`` to avoid a re-decode.
    """
    meta: dict[str, Any] = dict(sample.metadata)
    # Per-box attributes as flat lists aligned to the detections, so dataeval
    # reads them as per-object factors (a per-box key wins over a same-named
    # per-image passthrough key).
    meta.update(_detection_attributes(sample.detections))
    meta.update(_crowd_and_area(sample.detections))
    if sample.file_name is not None:
        meta["file_name"] = sample.file_name
    else:
        # ``file_name`` is declared ``str`` in OdDatumMetadata; never let an
        # unvalidated same-named passthrough/attribute value stand in for it.
        meta.pop("file_name", None)
    meta["id"] = sample.image_id
    height, width = sample.height, sample.width
    if height is None or width is None:
        if image is None and dimensions is None:
            image = od_input(sample, storage_options=storage_options, color_mode=color_mode)
        probed_width, probed_height = dimensions or (None, None)
        height = sample.height if sample.height is not None else probed_height
        width = sample.width if sample.width is not None else probed_width
        if height is None or width is None:
            if image is None:  # defensive fallback for custom callers
                image = od_input(sample, storage_options=storage_options, color_mode=color_mode)
            height = sample.height if sample.height is not None else int(image.shape[1])
            width = sample.width if sample.width is not None else int(image.shape[2])
    meta["height"] = height
    meta["width"] = width
    # The passthrough keys are open-ended, so the dict is built untyped and
    # narrowed once ``id`` (MAITE's only required key) is set.
    return cast(OdDatumMetadata, meta)


def build_od_item(
    sample: ImageObjectDetectionSample,
    *,
    storage_options: Mapping[str, Any] | None = None,
    color_mode: str = "rgb",
) -> tuple[np.ndarray, ObjectDetectionTarget, OdDatumMetadata]:
    """Build one MAITE OD item ``(image, target, datum_metadata)`` for ``sample``."""
    image = od_input(sample, storage_options=storage_options, color_mode=color_mode)
    return image, od_target(sample), od_metadata(sample, image, storage_options=storage_options, color_mode=color_mode)
