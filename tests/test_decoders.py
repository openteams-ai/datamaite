"""The private decoder interfaces (#170): one image and one video decoder, behaving as before."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest

from datamaite._decoders import Decoder, VideoProperties, get_image_decoder, get_video_decoder
from datamaite._formats.hmie.video_checks import probe_video
from tests._hmie_factory import VideoSpec, make_video

pytestmark = pytest.mark.optional


@pytest.fixture
def video(tmp_path: Path) -> Path:
    path = tmp_path / "v.mp4"
    make_video(path, VideoSpec(num_frames=12, fps=24.0, width=64, height=48))
    return path


class TestVideoDecoder:
    def test_default_is_a_maite_decoder_and_a_shared_instance(self) -> None:
        assert isinstance(get_video_decoder(), Decoder)
        assert get_video_decoder() is get_video_decoder()
        assert get_video_decoder({"anon": True}) is not get_video_decoder()

    def test_pickling_drops_storage_options(self) -> None:
        decoder = get_video_decoder({"secret_marker": "must-not-serialize"})
        assert b"must-not-serialize" not in pickle.dumps(decoder)

    def test_probe_matches_the_hmie_integrity_probe(self, video: Path) -> None:
        props = get_video_decoder().probe(video)
        assert props == probe_video(video)[0]
        assert (props.opened, props.fps, props.frame_count, props.width, props.height) == (True, 24.0, 12, 64, 48)

    def test_probe_of_an_unreadable_file_is_unopened(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.mp4"
        path.write_bytes(b"this is not a video file")
        assert get_video_decoder().probe(path) == VideoProperties(path=path, opened=False)

    def test_handle_reads_frames_from_one_open(self, video: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        av = pytest.importorskip("av")
        real_open = av.open
        opens = 0

        def counting_open(*args, **kwargs):  # type: ignore[no-untyped-def]
            nonlocal opens
            opens += 1
            return real_open(*args, **kwargs)

        monkeypatch.setattr(av, "open", counting_open)
        with get_video_decoder().open_video(video) as handle:
            props = handle.properties()
            frames = [handle.frame_at(index) for index in range(props.frame_count)]
            assert handle.decodes_at(props.frame_count - 1)
        assert opens == 1
        assert all(frame is not None and frame.shape == (48, 64, 3) for frame in frames)

    def test_frame_extraction_and_maite_stream_see_the_same_frames(self, video: Path) -> None:
        decoder = get_video_decoder()
        bgr = list(decoder.iter_frames(video))
        rgb = [frame.pixels for frame in decoder.stream(str(video), None)]
        assert len(bgr) == len(rgb) == 12
        # Two backends (OpenCV, PyAV) over one codec: same frames, near-same pixels.
        for left, right in zip(bgr, rgb, strict=True):
            diff = np.abs(left[:, :, ::-1].transpose(2, 0, 1).astype(int) - right.astype(int))
            assert diff.mean() < 2

    def test_probe_details_reports_the_flat_mp4_fields(self, video: Path) -> None:
        details = get_video_decoder().probe_details(video)
        assert details["opened"] is True
        assert (details["width"], details["height"], details["frame_count"]) == (64, 48, 12)
        assert details["first_frame_decodable"] is True


class TestImageDecoder:
    def test_path_and_bytes_decode_alike(self, tmp_path: Path) -> None:
        cv2 = pytest.importorskip("cv2")
        image = np.random.default_rng(0).integers(0, 255, (9, 7, 3), dtype=np.uint8)
        path = tmp_path / "x.png"
        cv2.imwrite(str(path), image)
        decoder = get_image_decoder()
        for flags in ({}, {"color": True}, {"gray": True}):
            from_path = decoder.decode_path(path, **flags)
            assert from_path is not None
            np.testing.assert_array_equal(from_path, decoder.decode_bytes(path.read_bytes(), **flags))
        np.testing.assert_array_equal(decoder.decode_path(path), image)

    def test_tiff_bands_only_for_what_opencv_cannot_read_as_stored(self, tmp_path: Path) -> None:
        tifffile = pytest.importorskip("tifffile")
        rgb = tmp_path / "rgb.tif"
        tifffile.imwrite(rgb, np.zeros((4, 5, 3), dtype=np.uint8), photometric="rgb")
        bands = np.arange(13 * 4 * 5, dtype=np.uint16).reshape(13, 4, 5)
        multiband = tmp_path / "bands.tif"
        tifffile.imwrite(multiband, bands, photometric="minisblack", planarconfig="separate")

        decoder = get_image_decoder()
        assert decoder.decode_tiff_bands(rgb) is None
        decoded = decoder.decode_tiff_bands(multiband.read_bytes())
        assert decoded is not None
        np.testing.assert_array_equal(decoded, bands.transpose(1, 2, 0))
