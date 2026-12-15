"""Shared storage-neutral I/O adapters built on UPath/fsspec.

Formats describe layouts; this module handles resource copying, probing, and
filesystem operations that native libraries cannot perform portably themselves.
Decoding pixels is :mod:`datamaite._decoders`' job.
"""

from __future__ import annotations

import contextlib
import contextvars
import shutil
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO

from datamaite._image_header import read_image_header
from datamaite._upath import is_remote_path, local_open_target, storage_options_for, to_dataset_path

_COPY_BUFFER_SIZE = 1024 * 1024
#: Public: :mod:`datamaite._safetensors` imports this as its pre-read early-out.
MAX_DECODED_IMAGE_PIXELS = 200_000_000
_SOURCE_STORAGE_OPTIONS: contextvars.ContextVar[Mapping[str, Any] | None] = contextvars.ContextVar(
    "datamaite_source_storage_options", default=None
)
_WRITE_MODE: contextvars.ContextVar[str | None] = contextvars.ContextVar("datamaite_write_mode", default=None)


def runtime_storage_options(dataset: object) -> Mapping[str, Any]:
    """Private resolver options retained by a loaded dataset."""
    return getattr(dataset, "_runtime_storage_options", {})


@contextlib.contextmanager
def source_storage_context(dataset: object, override: Mapping[str, Any] | None = None) -> Iterator[None]:
    """Make a dataset's resolver available to deeply nested writer helpers."""
    token = _SOURCE_STORAGE_OPTIONS.set(override if override is not None else runtime_storage_options(dataset))
    try:
        yield
    finally:
        _SOURCE_STORAGE_OPTIONS.reset(token)


@contextlib.contextmanager
def write_mode_context(mode: str) -> Iterator[None]:
    token = _WRITE_MODE.set(mode)
    try:
        yield
    finally:
        _WRITE_MODE.reset(token)


def current_write_mode() -> str | None:
    """Active module-level write mode, or None for direct Writer.write calls."""
    return _WRITE_MODE.get()


def source_path(value: str | Path) -> Path:
    """Resolve a source record URI using the active writer dataset session."""
    return to_dataset_path(value, _SOURCE_STORAGE_OPTIONS.get() or {})


def ensure_directory(path: Path) -> None:
    """Create a local directory; object-store prefixes need no materialization."""
    if not is_remote_path(path):
        path.mkdir(parents=True, exist_ok=True)


def resolve_path(base: Path, value: str | Path | None) -> Path:
    """Resolve a format-declared path without losing its configured backend."""
    if value is None:
        return base
    if not isinstance(value, str):
        if getattr(value, "protocol", None):
            return value
        text = value.as_posix()
    else:
        text = value.strip()
    if "://" in text:
        return to_dataset_path(text, storage_options_for(base))
    posix = PurePosixPath(text.replace("\\", "/"))
    if posix.is_absolute():
        if is_remote_path(base):
            return base.with_segments(*posix.parts)  # type: ignore[attr-defined]
        return Path(text)
    return base.joinpath(*posix.parts)


def resource_key(path: str | Path, storage_options: Mapping[str, Any] | None = None) -> str:
    """Stable comparison key for a local or remote resource."""
    resolved = to_dataset_path(path, storage_options)
    if is_remote_path(resolved):
        return (
            f"{getattr(resolved, 'protocol', '')}://{getattr(resolved, 'path', str(resolved))}"
            f"@fs:{id(getattr(resolved, 'fs', None))}"
        )
    local = Path(local_open_target(resolved))  # file:// UPaths and plain paths share one key
    try:
        return str(local.resolve(strict=False))
    except OSError:
        return str(local)


def is_within(path: str | Path, root: str | Path) -> bool:
    """Backend-aware containment check; remote stores have no symlinks."""
    child = to_dataset_path(path)
    base = to_dataset_path(root)
    try:
        child_remote = is_remote_path(child)
        base_remote = is_remote_path(base)
        if child_remote != base_remote:
            return False
        if base_remote:
            if getattr(child, "protocol", "") != getattr(base, "protocol", ""):
                return False
            child.relative_to(base)
            return True
        # Compare as plain Paths: a file:// UPath is never relative to a
        # pathlib.Path (or vice versa), which would hide real containment.
        local_child = Path(local_open_target(child)).resolve(strict=False)
        return local_child.is_relative_to(Path(local_open_target(base)).resolve(strict=False))
    except (OSError, RuntimeError, ValueError):
        return False


def same_resource(left: str | Path, right: str | Path, storage_options: Mapping[str, Any] | None = None) -> bool:
    """Best-effort resource identity check without requiring both paths locally."""
    lhs = to_dataset_path(left, storage_options)
    rhs = to_dataset_path(right, storage_options)
    if is_remote_path(lhs) or is_remote_path(rhs):
        return (
            is_remote_path(lhs)
            and is_remote_path(rhs)
            and getattr(lhs, "fs", None) is getattr(rhs, "fs", None)
            and getattr(lhs, "path", str(lhs)) == getattr(rhs, "path", str(rhs))
        )
    return resource_key(lhs) == resource_key(rhs)


def copy_resource(
    source: str | Path,
    destination: str | Path,
    *,
    source_storage_options: Mapping[str, Any] | None = None,
    destination_storage_options: Mapping[str, Any] | None = None,
) -> Path:
    """Copy one resource locally, remotely, or across filesystems."""
    source_options = source_storage_options
    if source_options is None and isinstance(source, str):
        source_options = _SOURCE_STORAGE_OPTIONS.get() or {}
    src = to_dataset_path(source, source_options)
    dst = to_dataset_path(destination, destination_storage_options)
    ensure_directory(dst.parent)
    if same_resource(src, dst):
        return dst
    if not is_remote_path(src) and not is_remote_path(dst):
        shutil.copy2(local_open_target(src), local_open_target(dst))
        return dst

    src_fs = getattr(src, "fs", None)
    dst_fs = getattr(dst, "fs", None)
    if src_fs is not None and src_fs is dst_fs:
        try:
            copy_file = getattr(src_fs, "cp_file", None)
            if copy_file is None:
                copy_file = src_fs.copy  # type: ignore[attr-defined]
            copy_file(getattr(src, "path", str(src)), getattr(dst, "path", str(dst)))
            return dst
        except (AttributeError, NotImplementedError, OSError):
            pass
    try:
        with src.open("rb") as source_stream, dst.open("wb") as destination_stream:
            shutil.copyfileobj(source_stream, destination_stream, length=_COPY_BUFFER_SIZE)
    except Exception:
        with contextlib.suppress(Exception):
            remove_resource(dst, missing_ok=True)
        raise
    return dst


def remove_resource(path: Path, *, missing_ok: bool = False) -> None:
    """Delete one local file or remote object without bulk-delete assumptions."""
    try:
        if is_remote_path(path):
            path.fs.rm_file(path.path)  # type: ignore[attr-defined]
        else:
            path.unlink()
    except FileNotFoundError:
        if not missing_ok:
            raise


def remove_tree(path: Path) -> None:
    """Remove a local directory tree or remote object-store prefix."""
    if not is_remote_path(path):
        shutil.rmtree(path)
        return
    filesystem = path.fs  # type: ignore[attr-defined]
    names = filesystem.find(path.path)  # type: ignore[attr-defined]
    try:
        # Delete exactly the inventoried keys; S3-like backends can batch them.
        filesystem.rm(names)
    except OSError:
        # Some S3-compatible backends reject modern DeleteObjects checksum
        # negotiation, so fall back to bounded individual deletes.
        def delete_one(name: str) -> None:
            with contextlib.suppress(FileNotFoundError):
                filesystem.rm_file(name)

        with ThreadPoolExecutor(max_workers=min(16, len(names) or 1)) as executor:
            for start in range(0, len(names), 256):
                list(executor.map(delete_one, names[start : start + 256]))

    # Object stores have virtual directories; avoid one metadata request per
    # ancestor. memory:// alone retains explicit directory nodes in our
    # supported remote backends.
    if getattr(path, "protocol", "") != "memory":
        return
    root = PurePosixPath(path.path)  # type: ignore[attr-defined]
    directories: set[PurePosixPath] = {root}
    for name in names:
        parent = PurePosixPath(name).parent
        while parent != root.parent and parent.is_relative_to(root):
            directories.add(parent)
            parent = parent.parent
    for directory in sorted(directories, key=lambda item: len(item.parts), reverse=True):
        with contextlib.suppress(FileNotFoundError, OSError):
            filesystem.rmdir(str(directory))


def list_files(directory: Path, *, recursive: bool = False) -> list[Path]:
    """List files while reusing detailed object-store listings."""
    if not is_remote_path(directory):
        candidates = directory.rglob("*") if recursive else directory.iterdir()
        return sorted(path for path in candidates if path.is_file())
    try:
        details = directory.fs.find(  # type: ignore[attr-defined]
            directory.path,  # type: ignore[attr-defined]
            maxdepth=None if recursive else 1,
            withdirs=False,
            detail=True,
        )
        names = details.keys() if isinstance(details, dict) else details
        return sorted(directory.with_segments(name) for name in names)  # type: ignore[attr-defined]
    except (AttributeError, NotImplementedError, OSError):
        candidates = directory.rglob("*") if recursive else directory.iterdir()
        return sorted(path for path in candidates if path.is_file())


def resource_size(path: str | Path, storage_options: Mapping[str, Any] | None = None) -> int | None:
    """Return a resource's size through pathlib/fsspec metadata."""
    resolved = to_dataset_path(path, storage_options)
    try:
        return int(resolved.stat().st_size)
    except (OSError, TypeError, ValueError):
        return None


def read_resource_range(
    path: str | Path, start: int, end: int, storage_options: Mapping[str, Any] | None = None
) -> bytes:
    """Read bytes ``[start, end)`` without remote read-ahead.

    ``end`` is **exclusive**, the one convention shared by ``fs.cat_file``,
    safetensors ``data_offsets``, and Python slicing. A range reaching past the
    resource returns the short remainder rather than raising, so callers that
    care validate the returned length themselves.
    """
    if start < 0:
        raise ValueError(f"range start must be non-negative, got {start}")
    if end < start:
        raise ValueError(f"range end {end} must not precede start {start}")
    resolved = to_dataset_path(path, storage_options)
    if not is_remote_path(resolved):
        with resolved.open("rb") as stream:
            if start:
                stream.seek(start)
            return stream.read(end - start)
    return bytes(resolved.fs.cat_file(resolved.path, start=start, end=end))  # type: ignore[attr-defined]


def read_resource_prefix(path: str | Path, size: int, storage_options: Mapping[str, Any] | None = None) -> bytes:
    """Read at most ``size`` leading bytes without remote read-ahead."""
    if size < 0:
        raise ValueError(f"prefix size must be non-negative, got {size}")
    return read_resource_range(path, 0, size, storage_options)


def probe_image_dimensions(
    source: bytes | str | Path, storage_options: Mapping[str, Any] | None = None
) -> tuple[int, int] | None:
    """Read an image's decoded ``(width, height)`` from its header, without decoding pixels.

    EXIF orientation is applied, as OpenCV applies it when decoding, so this is
    the size the loaders and the MAITE datasets see.
    """
    header = read_image_header(source, storage_options)
    return header.display_size if header is not None else None


def sample_image_dimensions(sample: Any) -> tuple[int, int] | None:
    """Return an image record's ``(width, height)``: stored values, else probed from its image header.

    Several formats (VisDrone, YOLO, Hugging Face classification) do not store
    image dimensions, so records loaded from them carry ``None``. Writers whose
    output needs dimensions (normalized YOLO boxes, VisDrone whole-image crops,
    COCO ``images[]``) call this rather than dropping the sample. The header is
    read through the active writer session's source storage options; ``None``
    when the source is missing or not a probeable encoded image.
    """
    width, height = getattr(sample, "width", None), getattr(sample, "height", None)
    if (
        isinstance(width, int)
        and isinstance(height, int)
        and not isinstance(width, bool)
        and not isinstance(height, bool)
        and width > 0
        and height > 0
    ):
        return width, height
    source = getattr(sample, "image_bytes", None)
    if source is None:
        source = getattr(sample, "path_or_uri", None)
    if source is None:
        return None
    try:
        return probe_image_dimensions(source, _SOURCE_STORAGE_OPTIONS.get() or {})
    except (OSError, ValueError):
        return None


@contextlib.contextmanager
def open_video_source(path: str | Path, storage_options: Mapping[str, Any] | None = None) -> Iterator[str | BinaryIO]:
    """Yield a local filename or remote seekable fsspec stream for PyAV."""
    resolver_options = dict(storage_options or {})
    if "block_size" in resolver_options:
        block_size = resolver_options.pop("block_size")
        resolver_options.pop("default_block_size", None)
    else:
        block_size = resolver_options.pop("default_block_size", 8 * 1024 * 1024)
    resolved = to_dataset_path(path, resolver_options)
    if not is_remote_path(resolved):
        yield local_open_target(resolved)
        return
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size <= 0:
        raise ValueError(f"block_size must be a positive integer, got {block_size!r}")
    with resolved.open("rb", block_size=block_size) as stream:  # type: ignore[call-overload]
        yield stream
