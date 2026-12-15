"""Dataset validation: the public entry points and the validator registry.

:func:`validate`, :func:`validate_annotation` and :func:`validate_batches`
look up the :class:`Validator` registered for the requested
``DatasetFormat`` and delegate to it. A format without a registered
validator raises ``NotImplementedError`` naming the formats that are
supported. HMIE (``datamaite._formats.hmie.validator``) is currently the only
built-in validator; other formats may have loaders/writers without one.

The registry mirrors :mod:`datamaite.loaders` and :mod:`datamaite.writers`:
subclass :class:`Validator`, set ``format``, and decorate the class with
:func:`register_validator`.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from importlib import import_module
from pathlib import Path
from typing import Any, ClassVar, TypeVar, cast

from datamaite._cache import ValidationCache
from datamaite._types import DatasetFormat, Finding, Severity, ValidationResult
from datamaite._upath import to_dataset_path

logger: logging.Logger = logging.getLogger(__name__)


class Validator(ABC):
    """Contract for validating one on-disk dataset format.

    ``validate`` is required. ``validate_annotation`` (one annotation file
    plus its optional media) and ``find_batches`` (multi-batch discovery
    for :func:`validate_batches`) are optional: the defaults raise
    ``NotImplementedError`` naming the format.
    """

    #: On-disk format this validator handles. Every concrete subclass sets this.
    format: ClassVar[DatasetFormat]

    @abstractmethod
    def validate(self, path: Path, **options: Any) -> ValidationResult:
        """Validate the dataset rooted at ``path``.

        ``options`` are the keyword arguments of :func:`validate` other than
        ``path``, ``dataset_format`` and ``storage_options`` (``path`` is
        already resolved): ``check_video_integrity``, ``workers``,
        ``max_findings_per_check``, ``progress_callback``,
        ``status_callback`` and ``cache``. A validator ignores options that do
        not apply to its format.
        """
        raise NotImplementedError

    def validate_annotation(self, annotation_path: Path, video_path: Path | None, **options: Any) -> ValidationResult:
        """Validate one annotation file and its optional paired media."""
        raise NotImplementedError(f"Annotation validation for format {self.format.value!r} is not implemented")

    def find_batches(self, root: Path) -> list[Path]:
        """Return the batch directories under ``root`` for :func:`validate_batches`."""
        raise NotImplementedError(f"Batch discovery for format {self.format.value!r} is not implemented")


_ValidatorT = TypeVar("_ValidatorT", bound=Validator)
_VALIDATORS: dict[DatasetFormat, type[Validator]] = {}
_BUILTIN_VALIDATOR_MODULES = ("datamaite._formats.hmie.validator",)
_BUILTIN_VALIDATORS_IMPORTED = False


def _ensure_builtin_validators() -> None:
    """Import built-in validator modules once so their decorators register."""
    global _BUILTIN_VALIDATORS_IMPORTED
    if _BUILTIN_VALIDATORS_IMPORTED:
        return
    for module_name in _BUILTIN_VALIDATOR_MODULES:
        import_module(module_name)
    _BUILTIN_VALIDATORS_IMPORTED = True


def _coerce_format(dataset_format: DatasetFormat | str) -> DatasetFormat:
    return dataset_format if isinstance(dataset_format, DatasetFormat) else DatasetFormat(dataset_format.lower())


def register_validator(validator_cls: type[_ValidatorT]) -> type[_ValidatorT]:
    """Register ``validator_cls`` for its ``format``.

    Raises ``ValueError`` if a *different* class is already registered for the
    same format, so a duplicate fails loudly instead of silently shadowing the
    existing validator. Re-registering the same class (e.g. a module re-import)
    stays idempotent.
    """
    if validator_cls.__module__ not in _BUILTIN_VALIDATOR_MODULES:
        _ensure_builtin_validators()
    fmt = getattr(validator_cls, "format", None)
    if not isinstance(fmt, DatasetFormat):
        raise TypeError(f"{validator_cls.__name__} must set `format` to a DatasetFormat to be registered")
    existing = _VALIDATORS.get(fmt)
    if existing is not None and existing is not validator_cls:
        raise ValueError(f"A validator is already registered for {fmt.value!r}: {existing.__name__}")
    _VALIDATORS[fmt] = validator_cls
    return validator_cls


def available_validation_formats() -> list[DatasetFormat]:
    """Formats that currently have a registered validator, sorted by value."""
    _ensure_builtin_validators()
    return sorted(_VALIDATORS, key=lambda f: f.value)


def get_validator(dataset_format: DatasetFormat | str) -> Validator:
    """Return a validator instance for ``dataset_format``.

    Raises ``NotImplementedError`` naming the supported formats when no
    validator is registered for ``dataset_format``.
    """
    _ensure_builtin_validators()
    fmt = _coerce_format(dataset_format)
    validator_cls = _VALIDATORS.get(fmt)
    if validator_cls is None:
        supported = ", ".join(f.value for f in available_validation_formats()) or "none"
        raise NotImplementedError(
            f"Validation for format {fmt.value!r} is not implemented. Formats with a validator: {supported}"
        )
    return validator_cls()


def validate(
    path: str | Path,
    dataset_format: DatasetFormat | str = DatasetFormat.HMIE,
    *,
    check_video_integrity: bool = True,
    workers: int | None = None,
    max_findings_per_check: int | None = None,
    progress_callback: Callable[[], None] | None = None,
    status_callback: Callable[[str], None] | None = None,
    cache: ValidationCache | None = None,
    storage_options: Mapping[str, Any] | None = None,
) -> ValidationResult:
    """Validate a dataset at the given path with its format's registered validator.

    Parameters
    ----------
    path
        Root directory of the dataset.
    dataset_format
        Dataset format to validate against. Must have a registered validator
        (see :func:`available_validation_formats`); currently only
        ``DatasetFormat.HMIE`` does, and any other format raises
        ``NotImplementedError`` listing the supported ones. Renamed from
        ``format`` to avoid shadowing the builtin.
    check_video_integrity
        If True, attempt to open FMV files to verify they are not corrupted.
        Requires the ``fmv`` extra (``pip install datamaite[fmv]``).
    workers
        Number of worker processes for parallel per-pair validation.
        ``None`` (default) uses ``os.cpu_count()``. Pass ``1`` to force
        synchronous execution (useful for debugging or when the process
        pool overhead exceeds the gain on small datasets).
    max_findings_per_check
        Upper bound on how many individual findings to keep in the returned
        ``findings`` list per check name. ``None`` (default) keeps every
        finding. Use to bound memory when validating very large datasets.
        The ``finding_counts`` Counter on the result always reflects the
        true per-check total, even when findings are capped.
    storage_options
        fsspec filesystem/credential options applied when ``path`` is a
        cloud URL (``s3://``, ``gs://``, ``az://``). Ignored for local paths.

    Returns
    -------
    ValidationResult
        Contains pass/fail status, findings (possibly capped),
        finding_counts (always complete), and label histogram.
    """
    path = to_dataset_path(path, storage_options)
    validator = get_validator(dataset_format)
    return validator.validate(
        path,
        check_video_integrity=check_video_integrity,
        workers=workers,
        max_findings_per_check=max_findings_per_check,
        progress_callback=progress_callback,
        status_callback=status_callback,
        cache=cache,
    )


def validate_annotation(
    annotation_path: str | Path,
    video_path: str | Path | None = None,
    *,
    dataset_format: DatasetFormat | str = DatasetFormat.HMIE,
    check_video_integrity: bool = True,
    storage_options: Mapping[str, Any] | None = None,
) -> ValidationResult:
    """Validate a single annotation file and optionally its paired video.

    This is the lower-level entry point for validating individual files
    rather than discovering datasets in a directory tree.

    Parameters
    ----------
    annotation_path, video_path, dataset_format, check_video_integrity
        Mirror :func:`validate` where applicable (same ``check_video_integrity``
        kwarg name for consistency); ``dataset_format`` is explicit here so
        non-HMIE formats can be added without hardcoding the result tag.
    storage_options
        fsspec filesystem/credential options applied when either path is a
        cloud URL (``s3://``, ``gs://``, ``az://``). Ignored for local paths.
    """
    annotation_path = to_dataset_path(annotation_path, storage_options)
    video_path = to_dataset_path(video_path, storage_options) if video_path is not None else None
    validator = get_validator(dataset_format)
    return validator.validate_annotation(
        annotation_path,
        video_path,
        check_video_integrity=check_video_integrity,
    )


def validate_batches(
    root: str | Path | Iterable[Path],
    *,
    dataset_format: DatasetFormat | str = DatasetFormat.HMIE,
    check_video_integrity: bool = True,
    workers: int | None = None,
    max_findings_per_check: int | None = None,
    progress_callback: Callable[[], None] | None = None,
    status_callback: Callable[[str], None] | None = None,
    cache: ValidationCache | None = None,
    storage_options: Mapping[str, Any] | None = None,
) -> Iterator[tuple[Path, ValidationResult]]:
    """Validate multiple batches, yielding ``(batch_path, result)`` pairs.

    Parameters
    ----------
    root
        Either a single directory (``str`` or ``Path``) to discover batches
        under via the format validator's ``find_batches`` (for HMIE,
        :func:`find_batch_roots`), or an iterable of batch paths
        the caller has already discovered.
    dataset_format, check_video_integrity, workers, max_findings_per_check,
    progress_callback, status_callback, cache, storage_options
        Forwarded to :func:`validate` for every batch. ``storage_options``
        is also applied when coercing ``root`` itself for discovery.

    Yields
    ------
    tuple[Path, ValidationResult]
        One tuple per batch, in discovery order when ``root`` is
        a path, or in iteration order when ``root`` is an iterable.

    Raises
    ------
    NotImplementedError
        If no validator is registered for ``dataset_format``.
    ValueError
        If ``root`` is a path and discovery returns no batches -- a typo'd
        root is the common error, so we raise rather than silently yield
        nothing. An explicit empty iterable is respected (yields nothing).

    Notes
    -----
    Generator, not list: at scale (tens of thousands of batches) the caller
    should aggregate incrementally rather than buffer every result.

    Per-batch crash isolation: if :func:`validate` raises for a batch, the
    exception is converted into a ``ValidationResult`` carrying a single
    ``validate_crash`` ERROR finding. The loop continues with the next
    batch. This mirrors the ``worker_crash`` pattern used inside
    :func:`validate` for per-pair failures.
    """
    # UPath duck-types pathlib.Path but is not a subclass (universal-pathlib
    # >= 0.3), so an isinstance check alone would misroute remote roots into
    # the iterable-of-batches branch. hasattr(root, "is_dir") also defeats
    # pyright's narrowing here, so the path-like branch is cast explicitly.
    dataset_format = _coerce_format(dataset_format)
    validator = get_validator(dataset_format)
    if isinstance(root, (str, Path)) or hasattr(root, "is_dir"):
        batch_paths: list[Path] = validator.find_batches(to_dataset_path(cast(Path, root), storage_options))
        if not batch_paths:
            msg = f"No batches found under {root}"
            raise ValueError(msg)
    else:
        batch_paths = list(root)

    for batch in batch_paths:
        try:
            result = validate(
                batch,
                dataset_format=dataset_format,
                check_video_integrity=check_video_integrity,
                workers=workers,
                max_findings_per_check=max_findings_per_check,
                progress_callback=progress_callback,
                status_callback=status_callback,
                cache=cache,
                storage_options=storage_options,
            )
        except Exception as exc:
            result = _build_validate_crash_result(batch, dataset_format, exc)
        yield batch, result


def _build_validate_crash_result(
    batch: Path,
    dataset_format: DatasetFormat,
    exc: BaseException,
) -> ValidationResult:
    """Convert an uncaught exception from ``validate()`` into a
    ``ValidationResult`` carrying a single ``validate_crash`` ERROR finding.

    Shared by :func:`validate_batches` and ``_cli._run_batches`` so both
    multi-batch paths apply the same isolation: one bad batch becomes one
    failed result, not a run-wide abort.
    """
    logger.exception("validate() raised for batch %s", batch, exc_info=exc)
    crash = Finding(
        severity=Severity.ERROR,
        path=batch,
        check="validate_crash",
        message=f"{type(exc).__name__}: {exc}",
    )
    return ValidationResult(
        dataset_path=batch,
        dataset_format=dataset_format,
        passed=False,
        findings=[crash],
        label_histogram=Counter(),
        finding_counts=Counter({"validate_crash": 1}),
        finding_severity_counts={
            "error": Counter({"validate_crash": 1}),
            "warning": Counter(),
        },
    )
