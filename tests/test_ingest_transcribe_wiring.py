"""Stage 1 + 2 wiring checks.

These don't hit the network or run a real ASR model -- that's out of scope
for a unit test (and the spec itself flags fetching real broadcast clips as
a distribution-risk decision, not a build-time one). What we can and should
verify without either: that Stage 1's ffmpeg extraction produces the exact
mono/44.1k format the rest of the pipeline assumes, and that Stage 2's
output shape matches what config.Word / downstream stages expect.
"""
from __future__ import annotations

import json
import subprocess

import numpy as np
import pytest
import soundfile as sf

from songify.ingest import extract_audio, DEFAULT_SR
from songify.config import Word, words_to_json, words_from_json


def test_extract_audio_produces_mono_44k(tmp_path, voice_signal):
    x, fs = voice_signal
    src_wav = tmp_path / "stereo_src.wav"
    # Fabricate a "video-like" stereo, 48k source the way a real mp4's audio
    # track might arrive, and make sure Stage 1 normalizes it correctly.
    stereo = np.stack([x, x * 0.9], axis=1)
    sf.write(str(src_wav), stereo, 48000)

    # extract_audio expects a video container; ffmpeg handles a wav input
    # fine too, so this exercises the actual ffmpeg invocation end to end.
    out_wav = tmp_path / "source.wav"
    extract_audio(src_wav, out_wav)

    info = sf.info(str(out_wav))
    assert info.samplerate == DEFAULT_SR
    assert info.channels == 1


def test_words_roundtrip_json(tmp_path):
    words = [
        Word(word="circumstantial", start=1.2, end=1.9, speaker="guest"),
        Word(word="evidence", start=1.9, end=2.4, speaker="guest"),
    ]
    path = tmp_path / "words.json"
    words_to_json(words, str(path))

    raw = json.loads(path.read_text())
    assert raw[0]["word"] == "circumstantial"
    assert raw[1]["end"] == pytest.approx(2.4)

    loaded = words_from_json(str(path))
    assert loaded == words
