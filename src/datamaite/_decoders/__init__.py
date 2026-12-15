"""Private decoding interfaces: the one place datamaite imports image and video libraries.

Format, validation, I/O and MAITE code ask for a decoder here instead of
importing OpenCV, PyAV or tifffile (``tests/test_architecture.py`` enforces
this). Each kind has one default implementation; there is no user registry yet.

* :func:`get_image_decoder` -- an :class:`ImageDecoder` (OpenCV, plus tifffile
  for native-band TIFFs).
* :func:`get_video_decoder` -- a :class:`VideoDecoder`, a superset of the MAITE
  :class:`Decoder` protocol users may still pass to ``with_mot_options``.

The libraries are imported lazily, when something is decoded, so importing
this package needs only numpy.
"""

from __future__ import annotations

from datamaite._decoders.image import ImageDecoder, get_image_decoder, write_bgr_image
from datamaite._decoders.video import (
    DecodedFrame,
    Decoder,
    VideoBackendUnavailable,
    VideoDecoder,
    VideoHandle,
    VideoInfo,
    VideoProperties,
    get_video_decoder,
)

__all__ = [
    "DecodedFrame",
    "Decoder",
    "ImageDecoder",
    "VideoBackendUnavailable",
    "VideoDecoder",
    "VideoHandle",
    "VideoInfo",
    "VideoProperties",
    "get_image_decoder",
    "get_video_decoder",
    "write_bgr_image",
]
