"""Stage 10 -- mix: ducking, slapback delay, loudness normalization."""
from __future__ import annotations

import numpy as np

from songify.mix import (
    sidechain_duck,
    add_slapback_delay,
    normalize_lufs,
    measure_lufs,
    mix_tracks,
)

FS = 44100


def _tone(freq, seconds, fs=FS, amp=0.5):
    t = np.arange(int(seconds * fs)) / fs
    return amp * np.sin(2 * np.pi * freq * t)


def test_sidechain_duck_reduces_beat_when_vocal_loud():
    vocal = _tone(200, 2.0, amp=0.8)
    beat = _tone(100, 2.0, amp=0.8)
    ducked = sidechain_duck(vocal, beat, FS, duck_db=6.0)

    # RMS of ducked beat should be noticeably lower than the original beat
    # since the vocal is loud throughout.
    assert np.sqrt(np.mean(ducked**2)) < np.sqrt(np.mean(beat**2))


def test_sidechain_duck_leaves_beat_alone_when_vocal_silent():
    vocal = np.zeros(int(1.0 * FS))
    beat = _tone(100, 1.0, amp=0.5)
    ducked = sidechain_duck(vocal, beat, FS, duck_db=6.0)
    # With no vocal energy, gain should approach 1.0 (no ducking).
    assert np.sqrt(np.mean(ducked**2)) > 0.9 * np.sqrt(np.mean(beat**2))


def test_add_slapback_delay_only_affects_specified_region():
    audio = _tone(220, 2.0, amp=0.3)
    out = add_slapback_delay(audio, FS, regions=[(0.5, 1.0)], delay_ms=100, decay=0.5)

    outside = slice(0, int(0.4 * FS))
    inside = slice(int(0.5 * FS), int(1.0 * FS))
    assert np.allclose(out[outside], audio[outside])
    assert not np.allclose(out[inside], audio[inside])


def test_normalize_lufs_moves_toward_target():
    audio = _tone(300, 3.0, amp=0.05)  # quiet
    normalized = normalize_lufs(audio, FS, target_lufs=-14.0)
    before = measure_lufs(audio, FS)
    after = measure_lufs(normalized, FS)
    assert after > before  # got louder toward -14
    assert abs(after - (-14.0)) < 1.0


def test_normalize_lufs_never_clips():
    audio = _tone(300, 2.0, amp=0.99)
    normalized = normalize_lufs(audio, FS, target_lufs=-6.0)  # aggressive target
    assert np.max(np.abs(normalized)) <= 1.0


def test_mix_tracks_end_to_end_is_finite_and_bounded():
    vocal = _tone(220, 4.0, amp=0.6)
    beat = _tone(80, 4.0, amp=0.6)
    mixed = mix_tracks(vocal, beat, FS, hook_regions=[(2.0, 3.0)])
    assert np.all(np.isfinite(mixed))
    assert np.max(np.abs(mixed)) <= 1.0
