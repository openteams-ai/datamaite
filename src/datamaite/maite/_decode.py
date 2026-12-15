"""Video decoding for the MAITE adapters.

MAITE's multi-object-tracking input is a ``VideoStream`` (an iterable of
``VideoFrame`` objects carrying decoded ``pixels`` plus ``time_s`` / ``pts`` /
``frame_index``); the object-detection adapter needs single decoded frames.

The default backend is :class:`PyAVDecoder` (libav via PyAV), which yields true
container ``pts`` / ``time_base`` / ``time_s`` rather than fps-derived
estimates. Callers can substitute any object satisfying the :class:`Decoder`
protocol. Both live in :mod:`datamaite._decoders.video`, the one module that
imports PyAV; they are re-exported here for the MAITE adapters and users.

``frame_index`` follows MAITE's definition: the zero-based position of a frame
within the *yielded* stream (decode/sampling output order), which is not
necessarily its absolute index in the source video.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from datamaite._decoders.video import DecodedFrame, Decoder, PyAVDecoder, VideoInfo, get_video_decoder
from datamaite._decoders.video import _PyAVStream as _PyAVStream  # streams pickled before #170 name this module

__all__ = ["DecodedFrame", "Decoder", "PyAVDecoder", "VideoInfo", "default_decoder", "resolve_video_info"]

logger = logging.getLogger(__name__)


def default_decoder(storage_options: Mapping[str, Any] | None = None) -> Decoder:
    """Return the default decoder, configured for a remote dataset when needed."""
    return get_video_decoder(storage_options)


def resolve_video_info(video_path: str, decoder: Decoder, fallback: VideoInfo) -> VideoInfo:
    """Probe ``video_path`` for accurate info, falling back on probe failure.

    PyAV gives the true container ``time_base`` and pixel dimensions. If the
    probe raises (unreadable/odd container), we fall back to ``fallback`` --
    built from the loader's stored metadata plus an fps-derived time base --
    so a single bad video degrades gracefully instead of aborting access.
    """
    try:
        return decoder.info(video_path)
    except Exception as exc:
        logger.warning("Video probe failed for %s (%s); using fallback metadata", video_path, exc)
        return fallback
