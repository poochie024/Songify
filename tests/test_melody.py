"""Build-order step 2: Stage 6, Mode A (snap-to-scale) -- the dumbest
possible melody, and the two hard rules that apply to every mode."""
from __future__ import annotations

import numpy as np

from songify.melody import snap_to_scale, apply_portamento, impose_melody
from songify.scales import freq_to_midi, scale_pitch_classes
from songify.config import WordNote


def test_snap_to_scale_lands_on_scale_pitch_classes():
    # A sweep of "off pitch" frequencies, all voiced.
    f0 = np.linspace(100, 400, 200)
    out = snap_to_scale(f0, key="D", scale="minor")

    midi = freq_to_midi(out)
    pcs = set(scale_pitch_classes("D", "minor"))
    snapped_pcs = set(np.round(midi).astype(int) % 12)
    assert snapped_pcs.issubset(pcs)


def test_snap_to_scale_leaves_unvoiced_frames_alone():
    f0 = np.array([0.0, 150.0, 0.0, 300.0, 0.0])
    out = snap_to_scale(f0, key="C", scale="major")
    assert out[0] == 0.0
    assert out[2] == 0.0
    assert out[4] == 0.0
    assert out[1] != 0.0
    assert out[3] != 0.0


def test_snap_to_scale_preserves_contour_direction():
    """A rising input contour should still be (weakly) rising after
    snapping -- Mode A preserves natural speech melody, it doesn't flatten
    it."""
    f0 = np.array([110.0, 130.0, 160.0, 200.0, 260.0])
    out = snap_to_scale(f0, key="C", scale="major_pentatonic")
    assert np.all(np.diff(out) >= 0)


def test_portamento_smooths_instant_jumps():
    frame_period_ms = 5.0
    n = 100
    f0 = np.full(n, 220.0)
    f0[50:] = 330.0  # instant jump halfway through a voiced run

    smoothed = apply_portamento(f0, frame_period_ms, ramp_ms=40.0)

    # Before smoothing, the single-frame step is huge.
    raw_step = np.abs(np.diff(f0)).max()
    smooth_step = np.abs(np.diff(smoothed)).max()
    assert smooth_step < raw_step

    # Ramp reaches both endpoints.
    assert np.isclose(smoothed[0], 220.0, atol=1.0)
    assert np.isclose(smoothed[-1], 330.0, atol=1.0)


def test_portamento_does_not_bridge_unvoiced_gap():
    frame_period_ms = 5.0
    f0 = np.array([220.0] * 10 + [0.0] * 5 + [330.0] * 10)
    smoothed = apply_portamento(f0, frame_period_ms, ramp_ms=40.0)
    # Unvoiced frames must stay exactly zero -- portamento is not allowed
    # to smear pitch into consonant/silence frames.
    assert np.all(smoothed[10:15] == 0.0)


def test_impose_melody_overrides_only_word_range():
    frame_period = 0.005
    n = 400
    t = np.arange(n) * frame_period
    f0 = np.full(n, 150.0)

    notes = [WordNote(word="hook", start=1.0, end=1.5, scale_degree=2)]
    out = impose_melody(f0, t, notes, key="D", scale="minor")

    in_range = (t >= 1.0) & (t < 1.5)
    assert np.all(out[~in_range] == 150.0)
    assert np.all(out[in_range] != 150.0)
    # All overridden frames should be one flat pitch (imposed melody, not contour).
    assert len(set(np.round(out[in_range], 3))) == 1
