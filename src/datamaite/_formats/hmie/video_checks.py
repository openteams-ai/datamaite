"""Video integrity checks for HMIE/Scale datasets.

The checks decide what counts as a broken video; the default video decoder
(:func:`datamaite._decoders.get_video_decoder`) opens it once and reads the
metadata and frames they inspect.
"""

from __future__ import annotations

import logging
from pathlib import Path

from datamaite._decoders import VideoBackendUnavailable, VideoHandle, VideoProperties, get_video_decoder
from datamaite._types import Finding, Severity

__all__ = ["VideoProperties", "probe_video"]

logger = logging.getLogger(__name__)


# Frame sampling parameters -- tuned for cheap FMV quality probes.
# Each sampled frame is ~20ms of hardware decode, so 10 samples ~= 200ms
# which is small relative to the initial open + first-frame read cost.
_FRAME_SAMPLE_COUNT = 10
# Variance floor below which a frame is considered flat (stuck/black/white).
# Numpy std on uint8 pixel values across all channels.
#
# Tuning note: 1.0 only catches truly solid-color frames (stuck codec
# output, dead sensor, corrupted decoder state). Real FMV in IR or
# low-light conditions can legitimately have std around 3-8 on uniform
# sky/terrain -- a stricter threshold like 2.0 was producing ~3-5%
# false positives on real CDAO data.
_FLAT_FRAME_STD_THRESHOLD = 1.0
# If more than this fraction of sampled frames are flat, the video is bad.
# Raised from 0.3 to 0.5 because short title cards, IR warmup sequences,
# and intentional fade-to-black intros are common in real FMV and should
# not fail an otherwise-valid snippet.
_FLAT_FRAME_FAIL_RATIO = 0.5


def probe_video(video_path: Path) -> tuple[VideoProperties, list[Finding]]:
    """Open a video once and extract cached properties plus integrity findings.

    This is the single-open entry point. Callers that need both integrity
    and consistency checks should use this + pass the returned VideoProperties
    to check_video_annotation_consistency() to avoid a second open.

    Frame-level integrity checks (stuck/black frames, mid-video decode,
    last-frame decode) are performed here while the video is already open.

    ``video_path`` may be a remote ``UPath`` (``s3://``, ``gs://``,
    ``az://``): the decoder streams the container through a seekable fsspec
    file object, transferring only the ranges it reads in 1 MiB blocks.
    Findings always report the logical dataset path.

    Requires the ``fmv`` extra: pip install datamaite[fmv]
    """
    findings: list[Finding] = []

    try:
        handle = get_video_decoder().open_video(video_path)
    except VideoBackendUnavailable as exc:
        findings.append(
            Finding(
                severity=Severity.WARNING,
                path=video_path,
                check="video_dependency",
                message=str(exc),
            )
        )
        return VideoProperties(path=video_path, opened=False), findings
    except Exception:
        # Bad bytes, missing remote object, or transport failure: all
        # collapse to "cannot open", mirroring the old capture semantics.
        findings.append(
            Finding(
                severity=Severity.ERROR,
                path=video_path,
                check="video_open",
                message="Cannot open video file",
            )
        )
        return VideoProperties(path=video_path, opened=False), findings

    with handle:
        props = _probe_with_handle(handle, video_path, findings)
    if not props.opened:
        return props, findings

    _append_metadata_findings(props, findings)
    return props, findings


def _probe_with_handle(handle: VideoHandle, video_path: Path, findings: list[Finding]) -> VideoProperties:
    """Read properties and run the frame checks on an open video.

    Returns an un-opened VideoProperties when the file has no video stream
    or throws while reading metadata. Frame-sample and mid/last-frame
    integrity checks run here while the video is still open.
    """
    try:
        props = handle.properties()
        if not props.opened:
            findings.append(
                Finding(
                    severity=Severity.ERROR,
                    path=video_path,
                    check="video_open",
                    message="Cannot open video file",
                )
            )
            return props

        _check_frame_samples(handle, video_path, props.frame_count, findings)
        _check_mid_and_last_frame(handle, video_path, props.frame_count, findings)
    except Exception as e:
        # Decoders raise on malformed containers, OSError on flaky transports,
        # etc. Surface it as a finding instead of letting the worker crash
        # -- a single bad video must not kill a whole 60K-pair run.
        findings.append(
            Finding(
                severity=Severity.ERROR,
                path=video_path,
                check="video_probe_error",
                message=f"Error probing video: {type(e).__name__}: {e}",
            )
        )
        return VideoProperties(path=video_path, opened=False)
    return props


def _append_metadata_findings(props: VideoProperties, findings: list[Finding]) -> None:
    """Emit findings for suspicious video-level metadata values."""
    if props.frame_count <= 0:
        findings.append(
            Finding(
                severity=Severity.ERROR,
                path=props.path,
                check="video_frame_count",
                message=f"Video reports {props.frame_count} frames",
            )
        )

    if props.fps <= 0 or props.fps > 240:
        findings.append(
            Finding(
                severity=Severity.WARNING,
                path=props.path,
                check="video_fps",
                message=f"Unusual FPS: {props.fps}",
            )
        )

    if props.width <= 0 or props.height <= 0:
        findings.append(
            Finding(
                severity=Severity.ERROR,
                path=props.path,
                check="video_resolution",
                message=f"Invalid resolution: {props.width}x{props.height}",
            )
        )

    if not props.first_frame_decodable:
        findings.append(
            Finding(
                severity=Severity.ERROR,
                path=props.path,
                check="video_first_frame",
                message="Cannot decode first frame",
            )
        )


def _check_frame_samples(
    handle: VideoHandle,
    video_path: Path,
    frame_count: int,
    findings: list[Finding],
) -> None:
    """Sample frames across the video and flag stuck/black/flat content.

    For each sampled frame compute numpy std across all pixels. A very
    low std means the frame is solid color (black, white, or stuck).
    If more than _FLAT_FRAME_FAIL_RATIO of samples are flat, emit an
    ERROR finding.
    """
    if frame_count <= 1:
        return

    import numpy as np

    # Sample uniformly across the video, but start from frame 1 rather than
    # frame 0. Frame 0 is often a title card, fade-in, or black leader -- a
    # legitimate "flat" frame that shouldn't count toward the failure ratio.
    # Skipping it removes a common source of false positives on real FMV.
    n_samples = min(_FRAME_SAMPLE_COUNT, frame_count - 1)
    if n_samples <= 0:
        return
    start_idx = 1
    end_idx = frame_count - 1
    step = max((end_idx - start_idx) // max(n_samples - 1, 1), 1)
    sample_indices = [min(start_idx + i * step, end_idx) for i in range(n_samples)]

    flat_count = 0
    sampled_count = 0
    for idx in sample_indices:
        pixels = handle.frame_at(idx)
        if pixels is None:
            continue
        sampled_count += 1
        if float(np.std(pixels[::4, ::4])) < _FLAT_FRAME_STD_THRESHOLD:
            flat_count += 1

    if sampled_count == 0:
        return  # other checks will catch an unreadable video

    flat_ratio = flat_count / sampled_count
    if flat_ratio > _FLAT_FRAME_FAIL_RATIO:
        findings.append(
            Finding(
                severity=Severity.ERROR,
                path=video_path,
                check="video_flat_frames",
                message=(
                    f"{flat_count}/{sampled_count} sampled frames are flat "
                    f"(std < {_FLAT_FRAME_STD_THRESHOLD}); video is likely corrupted or stuck"
                ),
            )
        )


def _check_mid_and_last_frame(
    handle: VideoHandle,
    video_path: Path,
    frame_count: int,
    findings: list[Finding],
) -> None:
    """Verify that the middle and last frames of the video can be decoded.

    Catches mid-video corruption that the first-frame check misses --
    HMIE videos commonly decode frame 0 cleanly and die halfway.

    WARNING, not ERROR: PyAV's keyframe-based seek semantics are codec-
    and container-dependent. With H.264 + B-frame reordering, a seek to
    a non-keyframe index lands on the nearest preceding keyframe rather
    than the exact frame -- the same FFmpeg decoder underneath any
    seek-based reader behaves this way, it isn't a PyAV shortcut. Until
    we have real CDAO data to measure the false-positive rate, these
    checks are advisory only -- they surface a suspicious video without
    failing its dataset. The video_first_frame and video_flat_frames
    checks still fire at ERROR level and catch catastrophic breakage.
    """
    if frame_count <= 1:
        return

    mid_idx = frame_count // 2
    last_idx = frame_count - 1

    if not handle.decodes_at(mid_idx):
        findings.append(
            Finding(
                severity=Severity.WARNING,
                path=video_path,
                check="video_mid_frame",
                message=f"Cannot decode middle frame (index {mid_idx})",
            )
        )

    if not handle.decodes_at(last_idx):
        findings.append(
            Finding(
                severity=Severity.WARNING,
                path=video_path,
                check="video_last_frame",
                message=f"Cannot decode last frame (index {last_idx})",
            )
        )
