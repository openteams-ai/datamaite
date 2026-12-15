"""The default video decoder: the only datamaite module that imports PyAV or OpenCV for video.

Two interfaces share one implementation:

* :class:`Decoder` -- the pluggable MAITE multi-object-tracking backend
  (``info`` / ``stream`` / ``decode_one``). Users may pass their own through
  ``BoxTrackDataset.with_mot_options(decoder=...)``.
* :class:`VideoDecoder` -- the internal superset the format and validation code
  uses: a metadata probe, a handle that keeps one container open for repeated
  seeks (HMIE integrity checks), the flat-MP4 probe, and BGR frame iteration
  for writers that extract frames.

Each operation keeps the backend it always had: PyAV for MAITE streams and the
HMIE probe, OpenCV for local flat-MP4 probing and frame extraction (PyAV for
remote sources).

``frame_index`` follows MAITE's definition: the zero-based position of a frame
within the *yielded* stream (decode/sampling output order), which is not
necessarily its absolute index in the source video.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from types import TracebackType
from typing import Any, Protocol, runtime_checkable

import numpy as np

from datamaite._io import open_video_source, resource_size, source_path
from datamaite._upath import is_remote_path, local_open_target, to_dataset_path

logger = logging.getLogger(__name__)


class VideoBackendUnavailable(ImportError):  # noqa: N818 - an ImportError, named for what is missing
    """The video decoding library is not installed."""


def _import_av() -> Any:
    """Import PyAV with an actionable task-extra hint."""
    try:
        import av  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError(
            "Video-backed MOT decoding requires PyAV. Install it with: pip install datamaite[fmv]"
        ) from exc
    return av


@dataclass(frozen=True)
class DecodedFrame:
    """One decoded frame; satisfies MAITE's ``VideoFrame`` protocol.

    ``pixels`` is a contiguous ``(C, H, W)`` uint8 RGB array. ``time_s`` and
    ``pts`` are the source frame's presentation time (seconds) and timestamp
    (in stream ``time_base`` units); ``frame_index`` is the position within
    the emitted stream.
    """

    pixels: np.ndarray
    time_s: float
    pts: int
    frame_index: int


@dataclass(frozen=True)
class VideoInfo:
    """Video-level facts needed for MAITE datum metadata."""

    width: int
    height: int
    time_base: Fraction
    size_bytes: int


@dataclass(frozen=True)
class VideoProperties:
    """Video metadata read from a single open container.

    Avoids the double-open cost when both integrity and consistency
    checks need the same video. At 60K datasets this saves ~100 min.
    """

    path: Path
    opened: bool
    fps: float = 0.0
    frame_count: int = 0
    width: int = 0
    height: int = 0
    first_frame_decodable: bool = False


@runtime_checkable
class Decoder(Protocol):
    """Pluggable video-decode backend used by the MAITE adapters."""

    def info(self, video_path: str) -> VideoInfo:
        """Return video-level dimensions, time base, and byte size."""
        ...

    def stream(self, video_path: str, source_indices: Sequence[int] | None) -> Iterable[DecodedFrame]:
        """Lazily yield frames.

        ``source_indices`` selects which source frames to emit, by their
        zero-based decode order in the source; ``None`` emits every frame.
        The returned iterable is re-iterable (each iteration re-opens the
        file), and emitted ``frame_index`` values run ``0..k-1`` in the order
        frames are yielded.
        """
        ...

    def decode_one(self, video_path: str, source_index: int) -> DecodedFrame:
        """Decode and return a single source frame by its decode-order index."""
        ...


class VideoHandle(Protocol):
    """One open video, for several reads without reopening it.

    Call :meth:`properties` first; the frame reads seek relative to it.
    """

    def properties(self) -> VideoProperties:
        """Read metadata and decode the first frame; ``opened=False`` if there is no video stream."""
        ...

    def frame_at(self, frame_index: int) -> np.ndarray | None:
        """Seek near ``frame_index`` and return the next frame as BGR ``(H, W, 3)`` uint8, or ``None``."""
        ...

    def decodes_at(self, frame_index: int) -> bool:
        """Whether seeking near ``frame_index`` yields a frame (no pixel conversion)."""
        ...

    def close(self) -> None: ...

    def __enter__(self) -> VideoHandle: ...

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None: ...


class VideoDecoder(Decoder, Protocol):
    """The internal video decoder interface: :class:`Decoder` plus probing and frame extraction."""

    def open_video(self, video_path: Path) -> VideoHandle:
        """Open ``video_path`` once for :class:`VideoHandle` reads.

        Raises :class:`VideoBackendUnavailable` when the backend is not
        installed, and any other exception when the file cannot be opened.
        """
        ...

    def probe(self, video_path: Path) -> VideoProperties:
        """Metadata and first-frame decodability; ``opened=False`` if unreadable."""
        ...

    def probe_details(self, video_path: str | Path) -> dict[str, Any]:
        """Portable codec, fps, frame-count, size and first-frame facts as a dict."""
        ...

    def iter_frames(self, video_path: str | Path) -> Iterator[np.ndarray]:
        """Yield every frame as BGR ``(H, W, 3)`` uint8, resolved in the active writer session."""
        ...


class _PyAVStream:
    """Re-iterable lazy stream over selected source frames of one video."""

    def __init__(
        self,
        video_path: str,
        source_indices: Sequence[int] | None,
        storage_options: Mapping[str, Any] | None = None,
    ) -> None:
        self._path = video_path
        self._storage_options = storage_options
        self._selection: set[int] | None = None if source_indices is None else set(source_indices)

    def __getstate__(self) -> dict[str, Any]:
        """Never serialize storage credentials with a public MAITE stream."""
        return {"_path": self._path, "_selection": self._selection, "_storage_options": None}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)

    def __iter__(self) -> Iterator[DecodedFrame]:
        av = _import_av()

        wanted = self._selection
        target = None if wanted is None else len(wanted)
        with open_video_source(self._path, self._storage_options) as source, av.open(source) as container:
            emitted = 0
            for source_index, frame in enumerate(container.decode(video=0)):
                if wanted is not None and source_index not in wanted:
                    continue
                # to_ndarray gives (H, W, C); MAITE wants (C, H, W).
                pixels = np.ascontiguousarray(frame.to_ndarray(format="rgb24").transpose(2, 0, 1))
                yield DecodedFrame(
                    pixels=pixels,
                    time_s=float(frame.time) if frame.time is not None else 0.0,
                    pts=int(frame.pts) if frame.pts is not None else 0,
                    frame_index=emitted,
                )
                emitted += 1
                if target is not None and emitted >= target:
                    break  # decoded every selected frame; no need to walk the tail


class PyAVDecoder:
    """Default :class:`Decoder` backed by PyAV (libav)."""

    def __init__(self, storage_options: Mapping[str, Any] | None = None) -> None:
        self._storage_options = storage_options

    def __getstate__(self) -> dict[str, Any]:
        """Reconstruct from ambient credentials after deserialization."""
        return {"_storage_options": None}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)

    def info(self, video_path: str) -> VideoInfo:
        av = _import_av()

        with open_video_source(video_path, self._storage_options) as source, av.open(source) as container:
            stream = container.streams.video[0]
            codec = stream.codec_context
            time_base = stream.time_base or Fraction(1, 1000)
            return VideoInfo(
                width=int(codec.width),
                height=int(codec.height),
                time_base=Fraction(time_base),
                size_bytes=resource_size(video_path, self._storage_options) or 0,
            )

    def stream(self, video_path: str, source_indices: Sequence[int] | None) -> Iterable[DecodedFrame]:
        return _PyAVStream(video_path, source_indices, self._storage_options)

    def decode_one(self, video_path: str, source_index: int) -> DecodedFrame:
        for frame in self.stream(video_path, [source_index]):
            return frame
        raise IndexError(f"frame {source_index} not found in {video_path}")


# Block size handed to fsspec when opening a remote video for probing.
# fsspec's default 5 MiB read-ahead over-fetches badly on the probe's
# seek-heavy access pattern (measured >100% of file size on ~90 MB clips;
# see tools/probe_bench/README.md); a 1 MiB block bounds a whole probe to
# ~13 MB regardless of file size.
_REMOTE_READ_BLOCK_SIZE = 1 << 20

_av_silenced = False


def _silence_av_logging(av) -> None:  # type: ignore[no-untyped-def]
    """Set PyAV/FFmpeg log level to PANIC once per process. Idempotent.

    FFmpeg writes decoder warnings straight to stderr. At tens of
    thousands of pairs with any corrupt videos, that makes CLI output
    unreadable; the findings carry the signal instead.

    ``av.logging.PANIC`` is the highest FFmpeg log-level threshold (only
    unrecoverable-crash messages pass it), used here purely to suppress
    decoder warning noise. The setting is process-wide, global FFmpeg/PyAV
    state, not scoped to this probe -- it also silences log output for any
    other PyAV consumer running in the same process (e.g. a notebook cell
    or another library opening containers alongside datamaite).
    """
    global _av_silenced
    if _av_silenced:
        return
    logging_mod = getattr(av, "logging", None)
    set_level = getattr(logging_mod, "set_level", None) if logging_mod is not None else None
    panic = getattr(logging_mod, "PANIC", None) if logging_mod is not None else None
    if set_level is not None and panic is not None:
        set_level(panic)
    _av_silenced = True


def open_av_container(
    av_module: Any,
    path: str | Path,
    storage_options: Mapping[str, Any] | None = None,
    *,
    block_size: int | None = None,
) -> tuple[Any, Any]:
    """Open a PyAV container and return it with the owned input source."""
    resolved = to_dataset_path(path, storage_options)
    source: Any
    if is_remote_path(resolved):
        open_options: dict[str, Any] = {}
        if block_size is not None:
            open_options["block_size"] = block_size
        source = resolved.open("rb", **open_options)
    else:
        source = local_open_target(resolved)
    try:
        return av_module.open(source), source
    except Exception:
        if hasattr(source, "close"):
            source.close()
        raise


def _decode_frame_at(container, stream, frame_index: int, fps: float):  # type: ignore[no-untyped-def]
    """Seek near ``frame_index`` and decode the next frame, or None.

    PyAV seeks land on the nearest preceding keyframe, not the exact
    frame index; the first decoded frame after the seek stands in for the
    requested index. That's inherent to keyframe-based seeking over the
    same FFmpeg decoder underneath (codec-dependent granularity), which
    is why the HMIE mid/last checks are WARNING-level.
    """
    if fps <= 0 or stream.time_base is None:
        return None
    try:
        container.seek(int(frame_index / fps / stream.time_base), stream=stream)
        return next(container.decode(stream), None)
    except Exception:
        return None


class _PyAVVideoHandle:
    """A :class:`VideoHandle` over one open PyAV container."""

    def __init__(self, video_path: Path, container: Any, source: Any) -> None:
        self._path = video_path
        self._container = container
        self._source = source
        self._stream: Any = None
        self._fps = 0.0

    def properties(self) -> VideoProperties:
        container = self._container
        stream = next((s for s in container.streams if s.type == "video"), None)
        if stream is None:
            return VideoProperties(path=self._path, opened=False)

        fps = float(stream.average_rate) if stream.average_rate else 0.0
        frame_count = int(stream.frames or 0)
        if frame_count <= 0 and stream.duration is not None and stream.time_base is not None and fps > 0:
            # Some containers omit the frame count; derive it from duration.
            frame_count = int(float(stream.duration * stream.time_base) * fps)
        width = int(stream.codec_context.width or 0)
        height = int(stream.codec_context.height or 0)

        first_frame = next(container.decode(stream), None)
        self._stream, self._fps = stream, fps
        return VideoProperties(
            path=self._path,
            opened=True,
            fps=fps,
            frame_count=frame_count,
            width=width,
            height=height,
            first_frame_decodable=first_frame is not None,
        )

    def _frame(self, frame_index: int) -> Any:
        if self._stream is None:
            raise RuntimeError("call properties() before reading frames")
        return _decode_frame_at(self._container, self._stream, frame_index, self._fps)

    def frame_at(self, frame_index: int) -> np.ndarray | None:
        frame = self._frame(frame_index)
        return None if frame is None else frame.to_ndarray(format="bgr24")

    def decodes_at(self, frame_index: int) -> bool:
        return self._frame(frame_index) is not None

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._container.close()
        if hasattr(self._source, "close"):
            self._source.close()

    def __enter__(self) -> _PyAVVideoHandle:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()


def _codec_tag_to_string(value: object) -> str | None:
    """Normalize a PyAV codec tag without confusing it with a codec name."""
    if isinstance(value, str):
        return value.strip("\x00 ").lower() or None
    if isinstance(value, int) and value > 0:
        token = "".join(chr((value >> (8 * index)) & 0xFF) for index in range(4))
        return token.strip("\x00 ").lower() or None
    return None


class DefaultVideoDecoder(PyAVDecoder):
    """The default :class:`VideoDecoder`: PyAV, plus OpenCV for local probing and frame extraction."""

    def open_video(self, video_path: Path) -> _PyAVVideoHandle:
        """Open ``video_path`` with PyAV, streaming remote objects in 1 MiB blocks.

        Silences FFmpeg's stderr logging process-wide (see
        :func:`_silence_av_logging`).
        """
        try:
            import av  # type: ignore[import-untyped]
        except ImportError as exc:
            raise VideoBackendUnavailable(
                "av (PyAV) not installed; install datamaite[fmv] to run video checks"
            ) from exc
        _silence_av_logging(av)
        container, source = open_av_container(av, video_path, self._storage_options, block_size=_REMOTE_READ_BLOCK_SIZE)
        return _PyAVVideoHandle(video_path, container, source)

    def probe(self, video_path: Path) -> VideoProperties:
        try:
            handle = self.open_video(video_path)
        except VideoBackendUnavailable:
            raise
        except Exception:
            return VideoProperties(path=video_path, opened=False)
        with handle:
            try:
                return handle.properties()
            except Exception:
                return VideoProperties(path=video_path, opened=False)

    def probe_details(self, video_path: str | Path) -> dict[str, Any]:
        """Collect portable video properties with local OpenCV and remote PyAV."""
        resolved = to_dataset_path(video_path, self._storage_options)
        if not is_remote_path(resolved):
            import cv2  # type: ignore[import-untyped]

            cap = cv2.VideoCapture(local_open_target(resolved))
            try:
                if not cap.isOpened():
                    return {"opened": False}
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                fourcc_raw = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
                fourcc = "".join(chr((fourcc_raw >> (8 * index)) & 0xFF) for index in range(4)).strip("\x00 ")
                ok, frame = cap.read()
                return {
                    "opened": True,
                    # OpenCV exposes a container fourcc, not an FFmpeg codec name.
                    "codec_name": None,
                    "codec_fourcc": fourcc.lower() or None,
                    "fps": fps,
                    "frame_count": frame_count,
                    "width": width,
                    "height": height,
                    "first_frame_decodable": bool(ok and frame is not None),
                }
            finally:
                cap.release()
        import av  # type: ignore[import-untyped]

        with open_video_source(resolved) as source, av.open(source) as container:
            stream = container.streams.video[0]
            codec_name = (stream.codec_context.name or "").lower()
            codec_fourcc = _codec_tag_to_string(stream.codec_context.codec_tag)
            fps = float(stream.average_rate or stream.base_rate or 0)
            frame_count = int(stream.frames or 0)
            if frame_count <= 0 and container.duration and fps > 0:
                frame_count = max(1, round(float(container.duration / av.time_base) * fps))
            return {
                "opened": True,
                "codec_name": codec_name or None,
                "codec_fourcc": codec_fourcc,
                "fps": fps,
                "frame_count": frame_count,
                "width": int(stream.codec_context.width or 0),
                "height": int(stream.codec_context.height or 0),
                "first_frame_decodable": next(container.decode(video=0), None) is not None,
            }

    def iter_frames(self, video_path: str | Path) -> Iterator[np.ndarray]:
        """Yield BGR frames using OpenCV locally and PyAV for remote streams."""
        resolved = source_path(video_path)
        if not is_remote_path(resolved):
            import cv2  # type: ignore[import-untyped]

            cap = cv2.VideoCapture(local_open_target(resolved))
            if not cap.isOpened():
                return
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    yield frame
            finally:
                cap.release()
            return
        import av  # type: ignore[import-untyped]

        with open_video_source(resolved) as source, av.open(source) as container:
            for frame in container.decode(video=0):
                yield frame.to_ndarray(format="bgr24")


_DEFAULT_VIDEO_DECODER = DefaultVideoDecoder()


def get_video_decoder(storage_options: Mapping[str, Any] | None = None) -> VideoDecoder:
    """Return the default video decoder, configured for a remote dataset when needed."""
    return DefaultVideoDecoder(storage_options) if storage_options else _DEFAULT_VIDEO_DECODER
