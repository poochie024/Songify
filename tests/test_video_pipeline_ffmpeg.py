"""Integration smoke tests for the ffmpeg-backed stages (4, 11, 12) against
a synthetic test video (ffmpeg's built-in `testsrc` pattern + a sine tone)
-- no real footage needed to verify the subprocess plumbing is correct."""
from __future__ import annotations

import shutil
import subprocess

import pytest
import soundfile as sf
import numpy as np

from songify.isolate import cut_segment, cut_video_segment
from songify.rhythm import StretchSegment
from songify.video import jumpcut_video, stretch_video_setpts, mux_audio_video
from songify.delivery import crop_to_9x16, write_srt, burn_captions
from songify.config import Word

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")


@pytest.fixture()
def synthetic_video(tmp_path):
    path = tmp_path / "source.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "testsrc=duration=4:size=640x360:rate=24",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=4",
            "-shortest",
            str(path),
        ],
        capture_output=True, text=True, check=True,
    )
    return path


def _duration(path) -> float:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(probe.stdout.strip())


def test_cut_video_segment(synthetic_video, tmp_path):
    out = cut_video_segment(synthetic_video, 1.0, 2.5, tmp_path / "cut.mp4")
    assert out.exists()
    assert abs(_duration(out) - 1.5) < 0.2


def test_cut_segment_wav_exact(tmp_path, voice_signal):
    x, fs = voice_signal
    wav_path = tmp_path / "in.wav"
    sf.write(str(wav_path), x, fs)
    out = cut_segment(wav_path, 0.5, 1.5, tmp_path / "seg.wav")
    y, fs2 = sf.read(str(out))
    assert fs2 == fs
    assert abs(len(y) / fs2 - 1.0) < 1e-3


def test_jumpcut_video_hits_target_duration(synthetic_video, tmp_path):
    out = jumpcut_video(synthetic_video, target_duration=3.0, out_path=tmp_path / "jump.mp4", cut_interval=0.5)
    assert out.exists()
    assert abs(_duration(out) - 3.0) < 0.3


def test_setpts_stretch_video(synthetic_video, tmp_path):
    plan = [
        StretchSegment(orig_start=0.0, orig_end=2.0, target_start=0.0, target_end=3.0),
        StretchSegment(orig_start=2.0, orig_end=4.0, target_start=3.0, target_end=4.0),
    ]
    out = stretch_video_setpts(synthetic_video, plan, tmp_path / "stretched.mp4")
    assert out.exists()
    # target total = 4.0s
    assert abs(_duration(out) - 4.0) < 0.5


def test_mux_audio_video(synthetic_video, tmp_path, voice_signal):
    x, fs = voice_signal
    audio_path = tmp_path / "audio.wav"
    sf.write(str(audio_path), x, fs)
    out = mux_audio_video(synthetic_video, audio_path, tmp_path / "muxed.mp4")
    assert out.exists()


def test_crop_to_9x16(synthetic_video, tmp_path):
    out = crop_to_9x16(synthetic_video, tmp_path / "cropped.mp4", width=360, height=640)
    assert out.exists()

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0", str(out)],
        capture_output=True, text=True, check=True,
    )
    w, h = probe.stdout.strip().split("x")
    assert (int(w), int(h)) == (360, 640)


def test_burn_captions(synthetic_video, tmp_path):
    words = [
        Word(word="circumstantial", start=0.2, end=1.0),
        Word(word="evidence", start=1.05, end=1.8),
    ]
    srt_path = write_srt(words, "circumstantial evidence", tmp_path / "cap.srt")
    assert "CIRCUMSTANTIAL EVIDENCE" in srt_path.read_text()

    out = burn_captions(synthetic_video, srt_path, tmp_path / "captioned.mp4")
    assert out.exists()
    assert out.stat().st_size > 0
