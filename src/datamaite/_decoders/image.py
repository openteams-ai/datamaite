"""The default image decoder: the only datamaite module that imports OpenCV or tifffile for images.

Encoded images (JPEG, PNG, TIFF, WebP, ...) decode with OpenCV into its BGR(A)
layout. TIFFs OpenCV cannot read as stored (multispectral, SAR, unusual
dtypes) decode with ``tifffile`` in their stored bands. Record-level choices
(colour mode, EXIF orientation, caching, crops) stay with the callers.
"""

from __future__ import annotations

import io
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any, Protocol

import numpy as np

from datamaite._image_header import parse_image_header
from datamaite._io import MAX_DECODED_IMAGE_PIXELS, ensure_directory, resource_size
from datamaite._safetensors import MAX_ENCODED_IMAGE_BYTES
from datamaite._upath import is_remote_path, local_open_target, to_dataset_path

# Private: bounds a whole-object encoded-image download. The safetensors reader
# bounds a tensor span and its H*W*3 output, which is a different budget with a
# coincidentally equal value -- see _safetensors.MAX_ENCODED_IMAGE_BYTES.
_MAX_REMOTE_ENCODED_IMAGE_BYTES = 256 * 1024 * 1024

# Single-band TIFF dtypes OpenCV decodes as stored. It rejects uint32, 64-bit
# integers, and float16, and widens 1-bit samples to uint8 {0, 255}.
_OPENCV_SINGLE_BAND_DTYPES = frozenset({"int8", "uint8", "int16", "uint16", "int32", "float32", "float64"})


class ImageDecoder(Protocol):
    """Decodes encoded images to arrays in the backend's channel order (BGR for OpenCV)."""

    def require(self, task_name: str, extra: str) -> None:
        """Raise an actionable ``ImportError`` if the decoding library is missing."""
        ...

    def decode_bytes(self, payload: bytes, *, color: bool = False, gray: bool = False) -> np.ndarray | None:
        """Decode encoded bytes; ``None`` if undecodable or over the pixel cap.

        ``gray`` decodes one luma channel, ``color`` forces 3-channel BGR, and
        neither keeps the stored layout (channel count and bit depth).
        """
        ...

    def decode_path(
        self,
        path: str | Path,
        storage_options: Mapping[str, Any] | None = None,
        *,
        color: bool = False,
        gray: bool = False,
    ) -> np.ndarray | None:
        """Decode a local or remote image file; flags as in :meth:`decode_bytes`."""
        ...

    def decode_tiff_bands(
        self, source: bytes | str | Path, storage_options: Mapping[str, Any] | None = None
    ) -> np.ndarray | None:
        """Decode a TIFF to ``(H, W, bands)`` in its stored dtype and band order.

        Returns ``None`` when :meth:`decode_bytes` / :meth:`decode_path` read the
        file as stored, so callers should use them. Raises ``OSError``,
        ``ValueError`` or ``IndexError`` for an unreadable or unsupported TIFF.
        """
        ...


def _imread_flags(cv2: Any, *, color: bool, gray: bool) -> int:
    """OpenCV read flags: ``gray`` wins over ``color``; neither is ``IMREAD_UNCHANGED``."""
    if gray:
        return cv2.IMREAD_GRAYSCALE
    return cv2.IMREAD_COLOR if color else cv2.IMREAD_UNCHANGED


class OpenCVImageDecoder:
    """The default :class:`ImageDecoder`: OpenCV, with ``tifffile`` for native-band TIFFs."""

    def require(self, task_name: str, extra: str) -> None:
        try:
            __import__("cv2")
        except ImportError as exc:
            raise ImportError(
                f"Indexing a {task_name} dataset as a MAITE dataset decodes images and needs OpenCV. "
                f"Install it with: pip install datamaite[{extra}]"
            ) from exc

    def decode_bytes(self, payload: bytes, *, color: bool = False, gray: bool = False) -> np.ndarray | None:
        """Decode bounded encoded bytes after rejecting oversized declared pixels."""
        import cv2  # type: ignore[import-untyped]

        header = parse_image_header(io.BytesIO(payload))
        dimensions = (header.width, header.height) if header is not None else None
        recognized = payload.startswith(
            (b"\x89PNG\r\n\x1a\n", b"GIF87a", b"GIF89a", b"BM", b"\xff\xd8", b"II", b"MM", b"RIFF")
        )
        if recognized and dimensions is None:
            return None
        if dimensions is not None and dimensions[0] * dimensions[1] > MAX_DECODED_IMAGE_PIXELS:
            return None
        encoded = np.frombuffer(payload, dtype=np.uint8)
        flags = _imread_flags(cv2, color=color, gray=gray)
        try:
            decoded = cv2.imdecode(encoded, flags) if encoded.size else None
        except cv2.error:
            return None
        if decoded is not None and decoded.shape[0] * decoded.shape[1] > MAX_DECODED_IMAGE_PIXELS:
            return None
        return decoded

    def decode_path(
        self,
        path: str | Path,
        storage_options: Mapping[str, Any] | None = None,
        *,
        color: bool = False,
        gray: bool = False,
    ) -> np.ndarray | None:
        """Decode an image as OpenCV BGR, retaining the native local fast path."""
        import cv2  # type: ignore[import-untyped]

        resolved = to_dataset_path(path, storage_options)
        flags = _imread_flags(cv2, color=color, gray=gray)
        if not is_remote_path(resolved):
            return cv2.imread(local_open_target(resolved), flags)
        try:
            size = resource_size(resolved)
            if size is not None and size > _MAX_REMOTE_ENCODED_IMAGE_BYTES:
                return None
            with resolved.open("rb") as stream:
                payload = stream.read(_MAX_REMOTE_ENCODED_IMAGE_BYTES + 1)
            if len(payload) > _MAX_REMOTE_ENCODED_IMAGE_BYTES:
                return None
            return self.decode_bytes(payload, color=color, gray=gray)
        except (OSError, cv2.error):
            return None

    def decode_tiff_bands(
        self, source: bytes | str | Path, storage_options: Mapping[str, Any] | None = None
    ) -> np.ndarray | None:
        """Decode a TIFF that OpenCV cannot read as stored with ``tifffile``.

        OpenCV is used only where it reads the stored values exactly (see
        :func:`_opencv_reads_as_stored`), so LZW/JPEG and palette TIFFs still decode
        without ``imagecodecs``. Elsewhere it rejects or silently alters the data:
        it keeps only the first band of 2-band, non-RGB, and band-separate
        (planar) rasters, premultiplies unassociated alpha, widens 1-bit samples,
        and rejects multi-band float, uint32, 64-bit, and float16 samples. So
        multispectral (e.g. 13-band Sentinel-2), SAR (e.g. 2-band float32
        Sentinel-1), RGBA, and unusual dtypes decode with ``tifffile``.
        """
        try:
            import tifffile
        except ImportError as exc:
            raise ImportError(
                "Decoding TIFFs with color_mode='native' needs tifffile. "
                "Install it with: pip install datamaite[od] (or datamaite[ic])"
            ) from exc

        with _open_encoded(source, storage_options) as stream, tifffile.TiffFile(stream) as tif:
            # Route on the whole series: OpenCV reads only the first page, so a
            # multi-page channel stack must not reach it.
            series = tif.series[0]
            if series.axes in ("YX", "YXS") and _opencv_reads_as_stored(tif.pages[0], tifffile):
                return None
            return _tiff_series_to_hwc(series)


def _opencv_reads_as_stored(page: Any, tifffile: Any) -> bool:
    """True when OpenCV decodes this TIFF page exactly as stored (checked on OpenCV 4.13).

    That is palette images (expanded to their colors), single-band images in
    :data:`_OPENCV_SINGLE_BAND_DTYPES`, and interleaved 8/16-bit RGB or YCbCr.
    """
    if page.photometric == tifffile.PHOTOMETRIC.PALETTE:
        return True
    if page.dtype is None:  # tifffile cannot decode it either; let OpenCV try
        return True
    dtype = np.dtype(page.dtype)
    if page.bitspersample != dtype.itemsize * 8:  # 1-bit, 12-bit, ...
        return False
    if page.samplesperpixel == 1:
        return dtype.name in _OPENCV_SINGLE_BAND_DTYPES
    return (
        page.samplesperpixel == 3
        and page.photometric in (tifffile.PHOTOMETRIC.RGB, tifffile.PHOTOMETRIC.YCBCR)
        and page.planarconfig == tifffile.PLANARCONFIG.CONTIG
        and dtype.name in ("uint8", "uint16")
    )


@contextmanager
def _open_encoded(source: bytes | str | Path, storage_options: Mapping[str, Any] | None) -> Iterator[IO[bytes]]:
    """A seekable binary stream over encoded bytes or a local or remote file."""
    if isinstance(source, bytes):
        yield io.BytesIO(source)
    else:
        with to_dataset_path(source, storage_options).open("rb") as stream:
            yield stream


def _tiff_series_to_hwc(series: Any) -> np.ndarray:
    """A TIFF image series as ``(H, W, bands)``; ``ValueError`` if unsupported.

    Single-band (``YX``), band-last (``YXS``), and band-first (``SYX``, or
    ``CYX`` for a multi-page channel stack such as OME-TIFF) layouts are
    supported. Other page stacks (``IYX``, ``QYX``, ``ZYX``, ``TYX``, ...) are
    rejected rather than read as bands: their pages may be time steps, depth
    slices, or separate images. The decoded size is checked before reading pixels, against the
    same byte cap as SafeTensors tensors, so a small compressed file cannot
    expand into an unbounded array.
    """
    layouts = {"YX": None, "YXS": None, "YXC": None, "SYX": (1, 2, 0), "CYX": (1, 2, 0)}
    axes = series.axes
    if axes not in layouts:
        raise ValueError(
            f"unsupported TIFF layout {axes!r}: native mode reads single images (YX, YXS) and channel "
            "stacks (SYX, CYX); label a multi-page channel stack's page axis as channels (C)"
        )
    shape = tuple(int(n) for n in series.shape)
    if shape[axes.index("Y")] * shape[axes.index("X")] > MAX_DECODED_IMAGE_PIXELS:
        raise ValueError("image exceeds the decoded-pixel cap")
    if int(np.prod(shape)) * np.dtype(series.dtype).itemsize > MAX_ENCODED_IMAGE_BYTES:
        raise ValueError(f"decoded raster {shape} {series.dtype} exceeds the {MAX_ENCODED_IMAGE_BYTES} byte cap")
    array = series.asarray()
    if axes == "YX":
        return array[:, :, None]
    order = layouts[axes]
    return array if order is None else np.transpose(array, order)


def write_bgr_image(path: Path, frame: np.ndarray, extension: str) -> None:
    """Encode an OpenCV BGR image and write it locally or as bytes remotely."""
    import cv2  # type: ignore[import-untyped]

    ensure_directory(path.parent)
    if not is_remote_path(path):
        if not cv2.imwrite(local_open_target(path), frame):
            raise OSError(f"OpenCV failed to write image: {path}")
        return
    ok, encoded = cv2.imencode(extension, frame)
    if not ok:
        raise OSError(f"OpenCV failed to encode image: {path}")
    path.write_bytes(encoded.tobytes())


_DEFAULT_IMAGE_DECODER = OpenCVImageDecoder()


def get_image_decoder() -> ImageDecoder:
    """Return the default image decoder."""
    return _DEFAULT_IMAGE_DECODER
