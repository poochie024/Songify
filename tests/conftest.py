"""Synthetic test fixtures.

We deliberately do NOT download real clips for tests: the spec itself flags
distribution/fair-use risk as the binding constraint on this project, and a
unit test has no business fetching copyrighted broadcast footage. Instead
we synthesize a voice-like signal: a glottal-pulse-ish sawtooth carrier
(rich harmonics, like a real voice) with a wandering pitch contour and a
couple of unvoiced (noise-only) gaps to stand in for consonants/silence.
This exercises everything the DSP chain cares about -- voiced/unvoiced
transitions, a moving f0, formant-ish spectral shape -- without touching
any real recording.
"""
from __future__ import annotations

import numpy as np
import pytest

FS = 44100


def make_voice_like_signal(
    duration: float = 2.0,
    fs: int = FS,
    f0_hz=(150.0, 220.0, 180.0),
    n_harmonics: int = 12,
) -> np.ndarray:
    n = int(duration * fs)
    t = np.arange(n) / fs

    # Smooth, wandering f0 contour interpolated across a few control points.
    cps = np.linspace(0, duration, len(f0_hz))
    f0_t = np.interp(t, cps, f0_hz)

    # Sawtooth-ish voice via additive harmonics with 1/k rolloff, phase
    # accumulated from the instantaneous f0 (proper FM-safe synthesis).
    phase = 2 * np.pi * np.cumsum(f0_t) / fs
    x = np.zeros(n)
    for k in range(1, n_harmonics + 1):
        x += (1.0 / k) * np.sin(k * phase)
    x /= np.max(np.abs(x))

    # Formant-ish coloration: a couple of resonant peaks so cheaptrick has
    # a non-flat envelope to capture (otherwise sp is trivially uniform).
    from scipy.signal import lfilter

    def resonator(sig, freq, q=8.0):
        w0 = 2 * np.pi * freq / fs
        r = 1 - (w0 / q)
        b = [1 - r]
        a = [1, -2 * r * np.cos(w0), r ** 2]
        return lfilter(b, a, sig)

    x = resonator(x, 700) + 0.6 * resonator(x, 1800)
    x /= np.max(np.abs(x)) * 1.05

    # Carve out two short unvoiced (noise-burst) gaps to stand in for
    # consonants/silence -- these are the frames Stage 6 must leave alone.
    voiced_mask = np.ones(n, dtype=bool)
    for gap_start_frac, gap_len in [(0.35, 0.08), (0.7, 0.06)]:
        s = int(gap_start_frac * n)
        e = s + int(gap_len * fs)
        e = min(e, n)
        rng = np.random.default_rng(0)
        x[s:e] = 0.05 * rng.standard_normal(e - s)
        voiced_mask[s:e] = False

    # Fade in/out to avoid click artifacts at the clip edges.
    fade = int(0.01 * fs)
    env = np.ones(n)
    env[:fade] = np.linspace(0, 1, fade)
    env[-fade:] = np.linspace(1, 0, fade)
    x *= env

    return x.astype(np.float64)


@pytest.fixture()
def voice_signal():
    return make_voice_like_signal(), FS


@pytest.fixture()
def voice_wav(tmp_path, voice_signal):
    import soundfile as sf

    x, fs = voice_signal
    path = tmp_path / "voice.wav"
    sf.write(str(path), x, fs)
    return path
