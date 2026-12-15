"""Tests for the validation module."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from datamaite._types import DatasetFormat, Severity
from datamaite.validation import validate, validate_annotation, validate_batches


def _raise_in_worker(pair, *, check_video):  # type: ignore[no-untyped-def]
    """Module-level function that always raises.

    Must live at module scope so it's picklable -- ProcessPoolExecutor
    workers need to reconstruct the callable in the child process. A
    closure or nested function would fail with PicklingError and never
    exercise the real parallel worker-crash path.
    """
    msg = "deterministic worker-side failure"
    raise RuntimeError(msg)


class TestValidate:
    def test_returns_result(self, single_snippet_hmie: Path) -> None:
        result = validate(single_snippet_hmie, dataset_format=DatasetFormat.HMIE, check_video_integrity=False)
        assert result.dataset_path == single_snippet_hmie
        assert result.dataset_format == DatasetFormat.HMIE

    def test_accepts_string_path(self, single_snippet_hmie: Path) -> None:
        result = validate(str(single_snippet_hmie), dataset_format="hmie", check_video_integrity=False)
        assert result.dataset_path == single_snippet_hmie

    def test_accepts_string_format(self, single_snippet_hmie: Path) -> None:
        result = validate(single_snippet_hmie, dataset_format="hmie", check_video_integrity=False)
        assert result.dataset_format == DatasetFormat.HMIE

    def test_unsupported_format(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="not a valid"):
            validate(tmp_path, dataset_format="unsupported")

    def test_supported_but_unimplemented_format_raises(self, tmp_path: Path) -> None:
        with pytest.raises(NotImplementedError, match="visdrone_video"):
            validate(tmp_path, dataset_format="visdrone_video")

    def test_nonexistent_path_fails(self, tmp_path: Path) -> None:
        result = validate(tmp_path / "nope")
        assert result.passed is False
        assert any(f.check == "path_exists" for f in result.findings)

    def test_file_not_dir_fails(self, tmp_path: Path) -> None:
        f = tmp_path / "file.txt"
        f.write_text("hi")
        result = validate(f)
        assert result.passed is False
        assert any(f.check == "path_is_dir" for f in result.findings)

    def test_empty_dir_fails(self, tmp_path: Path) -> None:
        result = validate(tmp_path)
        assert result.passed is False
        assert any(f.check == "discovery" for f in result.findings)

    def test_discovers_and_validates_snippets(self, single_snippet_hmie: Path) -> None:
        result = validate(single_snippet_hmie, check_video_integrity=False)
        # Should find and validate the annotation without errors
        errors = [f for f in result.findings if f.severity == Severity.ERROR]
        assert len(errors) == 0
        assert result.passed is True

    def test_skip_video_records_skipped_checks(self, single_snippet_hmie: Path) -> None:
        result = validate(single_snippet_hmie, check_video_integrity=False)
        assert result.skipped_checks == {"video_integrity", "video_annotation_consistency"}
        assert result.passed is True

    def test_video_check_on_records_no_skips(self, single_snippet_hmie: Path) -> None:
        result = validate(single_snippet_hmie, check_video_integrity=True, workers=1)
        assert result.skipped_checks == set()


class TestValidateAnnotation:
    def test_valid_annotation(self, valid_annotation: Path) -> None:
        result = validate_annotation(valid_annotation)
        assert result.passed is True
        errors = [f for f in result.findings if f.severity == Severity.ERROR]
        assert len(errors) == 0

    def test_invalid_annotation(self, invalid_annotation: Path) -> None:
        result = validate_annotation(invalid_annotation)
        assert result.passed is False

    def test_bad_json(self, bad_json: Path) -> None:
        result = validate_annotation(bad_json)
        assert result.passed is False

    def test_missing_video(self, valid_annotation: Path, tmp_path: Path) -> None:
        result = validate_annotation(valid_annotation, video_path=tmp_path / "missing.mp4")
        assert result.passed is False
        assert any(f.check == "video_missing" for f in result.findings)

    def test_skip_video(self, valid_annotation: Path) -> None:
        result = validate_annotation(valid_annotation, video_path=None, check_video_integrity=False)
        assert result.passed is True

    def test_supported_but_unimplemented_format_raises(self, valid_annotation: Path) -> None:
        with pytest.raises(NotImplementedError, match="motchallenge"):
            validate_annotation(valid_annotation, dataset_format="motchallenge")
        with pytest.raises(NotImplementedError, match="visdrone_video"):
            validate_annotation(valid_annotation, dataset_format="visdrone_video")

    def test_skip_video_records_skipped_checks(self, valid_annotation: Path) -> None:
        result = validate_annotation(valid_annotation, video_path=None, check_video_integrity=False)
        assert result.skipped_checks == {"video_integrity", "video_annotation_consistency"}
        assert result.passed is True

    def test_video_check_on_records_no_skips(self, valid_annotation: Path, tmp_path: Path) -> None:
        # Missing video is an ERROR, not a skip: skipped_checks stays empty.
        result = validate_annotation(valid_annotation, video_path=tmp_path / "missing.mp4")
        assert result.skipped_checks == set()

    def test_no_video_path_records_skips_even_with_check_on(self, valid_annotation: Path) -> None:
        # video_path=None with check_video_integrity=True (the default) runs no
        # FMV integrity or consistency checks, so they must be recorded as
        # skipped -- not silently rendered as a clean PASS.
        result = validate_annotation(valid_annotation, video_path=None)
        assert result.skipped_checks == {"video_integrity", "video_annotation_consistency"}
        assert result.passed is True


@pytest.mark.optional
class TestParallelWorkerCrash:
    def test_worker_side_exception_surfaces_as_finding(self, single_snippet_hmie: Path, monkeypatch) -> None:
        """A real ProcessPoolExecutor worker crash must become a worker_crash
        finding on the correct pair, not raise and abort the whole run.

        The existing monkeypatch-based test only covers the serial path:
        replacing ``_validate_pair`` in the parent process has no effect
        on child processes spawned by ProcessPoolExecutor. This test
        swaps the top-level ``_safe_validate_pair`` symbol (picklable
        module-level callable) so the children actually import the
        raising function and exercise the parallel crash handler.
        """
        # Build a dataset with 2+ pairs so parallelism is meaningful.
        from tests._hmie_factory import FullVideoSpec, SnippetSpec, make_hmie_dataset

        root = make_hmie_dataset(
            single_snippet_hmie.parent / "parallel_crash",
            [
                FullVideoSpec(
                    name="v_000000",
                    snippets=[
                        SnippetSpec(name="v_000001"),
                        SnippetSpec(name="v_000002"),
                    ],
                )
            ],
        )

        from datamaite._formats.hmie import validator as hmie_validator_module

        monkeypatch.setattr(hmie_validator_module, "_safe_validate_pair", _raise_in_worker)

        result = validate(root, check_video_integrity=False, workers=2)

        # Run must not raise. The crash must surface as a worker_crash
        # finding with the correct pair path (NOT the "<unknown>"
        # fallback used when the pool-level path can't identify the pair).
        crash_findings = [f for f in result.findings if f.check == "worker_crash"]
        assert len(crash_findings) >= 1
        assert all("RuntimeError" in f.message for f in crash_findings)
        assert all("deterministic worker-side failure" in f.message for f in crash_findings)

        # The path on each crash finding must be one of the real
        # annotation paths we discovered, not "<unknown>".
        crash_paths = {f.path for f in crash_findings}
        assert Path("<unknown>") not in crash_paths
        for cp in crash_paths:
            assert cp.name.startswith("CDAO_")

        # Overall passed must be False -- worker crashes are ERROR-level.
        assert result.passed is False

    def test_worker_side_exception_labels_stay_empty(self, single_snippet_hmie: Path, monkeypatch) -> None:
        """When a worker crashes, the label histogram must not inherit
        stale/partial data from the failed pair. Counter() is the correct
        placeholder."""
        from tests._hmie_factory import FullVideoSpec, SnippetSpec, make_hmie_dataset

        # Need at least 2 pairs so the parallel branch is actually taken
        # (workers is capped to min(N, len(pairs)), so len(pairs)=1 falls
        # back to the serial for-loop).
        root = make_hmie_dataset(
            single_snippet_hmie.parent / "parallel_crash_labels",
            [
                FullVideoSpec(
                    name="v_000000",
                    snippets=[
                        SnippetSpec(name="v_000001"),
                        SnippetSpec(name="v_000002"),
                    ],
                )
            ],
        )

        from datamaite._formats.hmie import validator as hmie_validator_module

        monkeypatch.setattr(hmie_validator_module, "_safe_validate_pair", _raise_in_worker)

        result = validate(root, check_video_integrity=False, workers=2)
        # All labels come from successfully-validated pairs. If every
        # pair crashed, histogram must stay empty (not partial).
        assert result.label_histogram == Counter()


def _make_two_batch_root(tmp_path: Path, valid_annotation_text: str) -> Path:
    """Create a root with two sibling batch directories.

    Mirrors the ``single_snippet_hmie`` fixture layout so ``find_batch_roots``
    recognises each child as a batch (snippet child with ``seq_*/`` container).
    """
    root = tmp_path / "root_with_batches"
    root.mkdir()
    for batch_name in ("batch_a", "batch_b"):
        batch = root / batch_name
        batch.mkdir()
        snippet = batch / f"{batch_name}_000001"
        snippet.mkdir()
        labeler = snippet / "labeler_a"
        labeler.mkdir()
        (labeler / "CDAO_test.json").write_text(valid_annotation_text)
        (snippet / "seq_mp4").mkdir()
        (snippet / "seq_mp4" / f"{batch_name}_000001.mp4").write_bytes(b"fake mp4")
    return root


class TestValidateBatches:
    def test_discovers_under_root_and_yields_tuples(self, tmp_path: Path, valid_annotation: Path) -> None:
        root = _make_two_batch_root(tmp_path, valid_annotation.read_text())

        results = list(validate_batches(root, check_video_integrity=False))

        assert len(results) == 2
        paths = [p for p, _ in results]
        assert paths == sorted(paths), "order should match find_batch_roots (sorted)"
        for batch_path, result in results:
            assert batch_path.is_dir()
            assert result.dataset_path == batch_path
            assert result.dataset_format == DatasetFormat.HMIE

    def test_accepts_iterable_of_batch_paths(self, tmp_path: Path, valid_annotation: Path) -> None:
        root = _make_two_batch_root(tmp_path, valid_annotation.read_text())
        batches = [root / "batch_b", root / "batch_a"]  # caller-chosen order

        results = list(validate_batches(batches, check_video_integrity=False))

        assert [p for p, _ in results] == batches, "iterable order must be preserved"

    def test_returns_iterator_not_list(self, tmp_path: Path, valid_annotation: Path) -> None:
        """Streaming matters at 60K batches -- caller shouldn't have to wait
        for every batch before iterating."""
        import collections.abc

        root = _make_two_batch_root(tmp_path, valid_annotation.read_text())
        it = validate_batches(root, check_video_integrity=False)
        assert isinstance(it, collections.abc.Iterator)
        assert not isinstance(it, list)

    def test_raises_on_empty_root_discovery(self, tmp_path: Path) -> None:
        """A typo'd root path is the common error; raise loudly rather than
        silently returning an empty iterator."""
        empty = tmp_path / "does_not_contain_batches"
        empty.mkdir()

        with pytest.raises(ValueError, match=r"[Nn]o batches"):
            list(validate_batches(empty))

    def test_empty_iterable_yields_nothing(self) -> None:
        """An explicit empty iterable is a legitimate input (caller did their
        own discovery and got nothing). Don't raise -- just yield nothing."""
        out = list(validate_batches([], check_video_integrity=False))
        assert out == []

    def test_crash_becomes_validate_crash_finding(
        self, tmp_path: Path, valid_annotation: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """If validate() raises for one batch, the helper must yield a
        ValidationResult carrying a validate_crash ERROR finding, not
        propagate the exception and kill the loop."""
        root = _make_two_batch_root(tmp_path, valid_annotation.read_text())

        from datamaite import validation as validation_module

        original = validation_module.validate
        bad_batch = root / "batch_a"

        def flaky_validate(path, *args, **kwargs):  # type: ignore[no-untyped-def]
            if Path(path) == bad_batch:
                msg = "boom"
                raise RuntimeError(msg)
            return original(path, *args, **kwargs)

        monkeypatch.setattr(validation_module, "validate", flaky_validate)

        results = list(validate_batches(root, check_video_integrity=False))

        assert len(results) == 2
        by_path = dict(results)
        crash_result = by_path[bad_batch]
        assert crash_result.passed is False
        crash_findings = [f for f in crash_result.findings if f.check == "validate_crash"]
        assert len(crash_findings) == 1
        assert crash_findings[0].severity == Severity.ERROR
        assert "RuntimeError" in crash_findings[0].message
        assert "boom" in crash_findings[0].message
        # The other batch must still have been validated normally.
        other = by_path[root / "batch_b"]
        assert not any(f.check == "validate_crash" for f in other.findings)

    def test_crash_result_summary_does_not_raise(
        self, tmp_path: Path, valid_annotation: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Rendering a validate_crash result via summary()/HTML/CLI text
        path must not blow up. _categorize_findings raises KeyError for
        check names missing from _CHECK_CATEGORIES; if validate_crash is
        not registered, the entire text/HTML output path explodes."""
        root = _make_two_batch_root(tmp_path, valid_annotation.read_text())

        from datamaite import validation as validation_module

        bad_batch = root / "batch_a"

        def always_crash(path, *args, **kwargs):  # type: ignore[no-untyped-def]
            msg = "boom"
            raise RuntimeError(msg)

        monkeypatch.setattr(validation_module, "validate", always_crash)

        crash_result = next(r for _, r in validate_batches([bad_batch], check_video_integrity=False))
        # The bug surfaces here -- _categorize_findings via summary().
        text = crash_result.summary(use_color=False)
        assert "FAIL" in text

    def test_forwards_check_video_integrity_kwarg(
        self, tmp_path: Path, valid_annotation: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Kwargs must reach validate(); otherwise the helper silently
        strips caller intent (e.g. CHECK_VIDEO=False gets ignored)."""
        root = _make_two_batch_root(tmp_path, valid_annotation.read_text())

        seen: list[bool] = []
        from datamaite import validation as validation_module

        original = validation_module.validate

        def spy(path, *args, **kwargs):  # type: ignore[no-untyped-def]
            seen.append(kwargs.get("check_video_integrity"))
            return original(path, *args, **kwargs)

        monkeypatch.setattr(validation_module, "validate", spy)

        list(validate_batches(root, check_video_integrity=False))
        assert seen == [False, False]


class TestCloudValidation:
    """Validation over a cloud-style (fsspec memory://) root.

    workers=1 everywhere: the memory filesystem is per-process, so
    subprocess workers would see an empty store.
    """

    def test_validate_memory_root_json_only(self, memory_root: Path) -> None:
        from tests._hmie_factory import SnippetSpec, VideoSpec, single_video_dataset

        single_video_dataset(
            memory_root,
            [
                SnippetSpec(name="video_001_000001", video=VideoSpec(corrupt=True)),
                SnippetSpec(name="video_001_000002", video=VideoSpec(corrupt=True)),
            ],
        )
        result = validate(str(memory_root), check_video_integrity=False, workers=1)
        assert result.passed
        assert result.annotation_count == 2

    @pytest.mark.optional
    def test_validate_memory_root_with_video_integrity(self, memory_root: Path, tmp_path: Path) -> None:
        pytest.importorskip("cv2")
        from tests._hmie_factory import SnippetSpec, single_video_dataset

        local_root = tmp_path / "ds"
        single_video_dataset(local_root, [SnippetSpec(name="video_001_000001")])
        for p in local_root.rglob("*"):
            if p.is_file():
                dest = memory_root / p.relative_to(local_root)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(p.read_bytes())

        result = validate(str(memory_root), workers=1)
        # End-to-end over the real remote branch: PyAV streams the video
        # from the in-memory filesystem, then consistency checks run.
        assert result.passed, result.summary(use_color=False)
        assert result.annotation_count == 1

    def test_validate_annotation_on_memory_paths(self, memory_root: Path) -> None:
        from tests._hmie_factory import SnippetSpec, VideoSpec, single_video_dataset

        single_video_dataset(
            memory_root,
            [SnippetSpec(name="video_001_000001", video=VideoSpec(corrupt=True))],
        )
        ann = next(iter((memory_root / "video_001_000000" / "video_001_000001" / "labeler_alpha").iterdir()))
        result = validate_annotation(str(ann), check_video_integrity=False)
        assert result.passed

    def test_validate_batches_memory_root(self, memory_root: Path) -> None:
        from tests._hmie_factory import SnippetSpec, VideoSpec, single_video_dataset

        single_video_dataset(
            memory_root,
            [SnippetSpec(name="video_001_000001", video=VideoSpec(corrupt=True))],
        )
        pairs = list(validate_batches(str(memory_root), check_video_integrity=False, workers=1))
        assert len(pairs) == 1
        batch_path, result = pairs[0]
        assert result.passed
        assert str(batch_path).endswith("video_001_000000")
        assert str(batch_path).startswith("memory://")

    def test_validate_batches_accepts_upath_instance(self, memory_root: Path) -> None:
        """A UPath root passed directly (not as ``str``) must not misroute into
        the iterable-of-batches branch -- UPath duck-types Path but is not a
        subclass of it (universal-pathlib >= 0.3)."""
        from tests._hmie_factory import SnippetSpec, VideoSpec, single_video_dataset

        single_video_dataset(
            memory_root,
            [SnippetSpec(name="video_001_000001", video=VideoSpec(corrupt=True))],
        )
        pairs = list(validate_batches(memory_root, check_video_integrity=False, workers=1))
        assert len(pairs) == 1
        batch_path, result = pairs[0]
        assert result.passed
        assert str(batch_path).endswith("video_001_000000")
        assert str(batch_path).startswith("memory://")

    @pytest.mark.optional
    def test_cache_hit_round_trips_cloud_finding_paths(self, memory_root: Path, tmp_path: Path) -> None:
        from datamaite._cache import ValidationCache
        from tests._hmie_factory import SnippetSpec, VideoSpec, single_video_dataset

        single_video_dataset(
            memory_root,
            [SnippetSpec(name="video_001_000001", video=VideoSpec(corrupt=True))],
        )
        cache = ValidationCache(tmp_path / "cache.db")
        try:
            validate(str(memory_root), workers=1, cache=cache)
            second = validate(str(memory_root), workers=1, cache=cache)
        finally:
            cache.close()
        assert second.cache_hits > 0
        # The corrupt video produces a video_open ERROR; on the cache-hit pass
        # its path must round-trip the URL scheme intact (Path() on the
        # deserialized finding path would mangle memory:// to memory:/).
        hit_paths = [str(f.path) for f in second.findings if f.check == "video_open"]
        assert hit_paths
        assert all(p.startswith("memory://") for p in hit_paths)


class TestValidatorRegistry:
    """The validator registry behind validate(), validate_annotation() and validate_batches()."""

    @pytest.fixture
    def isolated_registry(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Let a test register validators without leaking them into other tests."""
        from datamaite import validation as validation_module

        validation_module._ensure_builtin_validators()
        monkeypatch.setattr(validation_module, "_VALIDATORS", dict(validation_module._VALIDATORS))

    def test_hmie_is_registered(self) -> None:
        from datamaite._formats.hmie.validator import HmieValidator
        from datamaite.validation import available_validation_formats, get_validator

        assert available_validation_formats() == [DatasetFormat.HMIE]
        assert isinstance(get_validator("hmie"), HmieValidator)
        assert isinstance(get_validator(DatasetFormat.HMIE), HmieValidator)

    def test_unregistered_format_error_lists_supported_formats(self, tmp_path: Path) -> None:
        with pytest.raises(NotImplementedError, match=r"'coco'.*Formats with a validator: hmie"):
            validate(tmp_path, dataset_format="coco")
        with pytest.raises(NotImplementedError, match=r"'coco'.*Formats with a validator: hmie"):
            validate_annotation(tmp_path / "a.json", dataset_format="coco")
        with pytest.raises(NotImplementedError, match=r"'coco'.*Formats with a validator: hmie"):
            list(validate_batches(tmp_path, dataset_format="coco"))

    @pytest.mark.usefixtures("isolated_registry")
    def test_registered_validator_is_dispatched(self, tmp_path: Path) -> None:
        from collections.abc import Iterator

        from datamaite._types import ValidationResult
        from datamaite.validation import Validator, available_validation_formats, register_validator

        calls: list[tuple[str, Path, dict]] = []

        def _result(path: Path) -> ValidationResult:
            return ValidationResult(
                dataset_path=path,
                dataset_format=DatasetFormat.COCO,
                passed=True,
                findings=[],
                label_histogram=Counter(),
            )

        @register_validator
        class DummyCocoValidator(Validator):
            format = DatasetFormat.COCO

            def validate(self, path: Path, **options: object) -> ValidationResult:
                calls.append(("validate", path, options))
                return _result(path)

            def validate_annotation(
                self, annotation_path: Path, video_path: Path | None, **options: object
            ) -> ValidationResult:
                calls.append(("validate_annotation", annotation_path, {"video_path": video_path, **options}))
                return _result(annotation_path)

            def find_batches(self, root: Path) -> list[Path]:
                return [root / "b1", root / "b2"]

        assert DatasetFormat.COCO in available_validation_formats()

        result = validate(str(tmp_path), dataset_format="coco", check_video_integrity=False, workers=1)
        assert result.dataset_format == DatasetFormat.COCO
        assert calls[-1][0] == "validate"
        assert calls[-1][1] == tmp_path
        assert calls[-1][2]["check_video_integrity"] is False
        assert calls[-1][2]["workers"] == 1

        validate_annotation(tmp_path / "a.json", dataset_format=DatasetFormat.COCO)
        assert calls[-1][:2] == ("validate_annotation", tmp_path / "a.json")

        batches: Iterator[tuple[Path, ValidationResult]] = validate_batches(tmp_path, dataset_format="coco")
        assert [p for p, _ in batches] == [tmp_path / "b1", tmp_path / "b2"]

    @pytest.mark.usefixtures("isolated_registry")
    def test_optional_hooks_default_to_not_implemented(self, tmp_path: Path) -> None:
        from datamaite._types import ValidationResult
        from datamaite.validation import Validator, register_validator

        @register_validator
        class MinimalValidator(Validator):
            format = DatasetFormat.TAO

            def validate(self, path: Path, **options: object) -> ValidationResult:  # noqa: ARG002 - never called
                raise AssertionError

        with pytest.raises(NotImplementedError, match="Annotation validation for format 'tao'"):
            validate_annotation(tmp_path / "a.json", dataset_format="tao")
        with pytest.raises(NotImplementedError, match="Batch discovery for format 'tao'"):
            list(validate_batches(tmp_path, dataset_format="tao"))

    @pytest.mark.usefixtures("isolated_registry")
    def test_duplicate_registration_raises(self) -> None:
        from datamaite._types import ValidationResult
        from datamaite.validation import Validator, register_validator

        class OtherHmieValidator(Validator):
            format = DatasetFormat.HMIE

            def validate(self, path: Path, **options: object) -> ValidationResult:  # noqa: ARG002 - never called
                raise AssertionError

        with pytest.raises(ValueError, match="already registered for 'hmie': HmieValidator"):
            register_validator(OtherHmieValidator)

    @pytest.mark.usefixtures("isolated_registry")
    def test_reregistering_same_class_is_idempotent(self) -> None:
        from datamaite._formats.hmie.validator import HmieValidator
        from datamaite.validation import get_validator, register_validator

        assert register_validator(HmieValidator) is HmieValidator
        assert isinstance(get_validator("hmie"), HmieValidator)

    @pytest.mark.usefixtures("isolated_registry")
    def test_validator_without_format_is_rejected(self) -> None:
        from datamaite._types import ValidationResult
        from datamaite.validation import Validator, register_validator

        class NoFormatValidator(Validator):
            def validate(self, path: Path, **options: object) -> ValidationResult:  # noqa: ARG002 - never called
                raise AssertionError

        with pytest.raises(TypeError, match="must set `format`"):
            register_validator(NoFormatValidator)
