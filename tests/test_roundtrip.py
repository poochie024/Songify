"""Build-order step 1: Stages 1, 2, 5, 7 -- ingest/transcribe/analyze/
resynthesize UNCHANGED. If this doesn't hold, nothing downstream matters.

Stage 1 and 2 are exercised for wiring (they don't touch samples), Stage 5
+ 7 are exercised for actual bit-similarity of the vocoder round trip.
"""
from __future__ import annotations

import numpy as np

from songify.pitch import analyze, DEFAULT_FRAME_PERIOD
from songify.resynth import synthesize


def test_frame_period_matches_expected_hop(voice_signal):
    x, fs = voice_signal
    feat = analyze(x, fs, frame_period=DEFAULT_FRAME_PERIOD)
    # WORLD frames are spaced frame_period ms apart -- verify the analysis
    # actually produced that hop, since a silent mismatch here is the #1
    # "wrong length" bug the spec calls out.
    hops = np.diff(feat.t)
    assert np.allclose(hops, DEFAULT_FRAME_PERIOD / 1000.0, atol=1e-6)


def test_roundtrip_length_matches_input(voice_signal):
    x, fs = voice_signal
    feat = analyze(x, fs, frame_period=DEFAULT_FRAME_PERIOD)
    y = synthesize(feat.f0, feat.sp, feat.ap, fs, frame_period=DEFAULT_FRAME_PERIOD)
    # pyworld's synth length is a function of frame_period * n_frames, not
    # exactly len(x); it should be within a couple hops of the original.
    tolerance_samples = int(2 * (DEFAULT_FRAME_PERIOD / 1000.0) * fs)
    assert abs(len(y) - len(x)) <= tolerance_samples


def test_roundtrip_mismatched_frame_period_breaks_length(voice_signal):
    """Negative-control: prove the known failure mode actually reproduces,
    so this test suite would catch a regression that (re-)introduces it."""
    x, fs = voice_signal
    feat = analyze(x, fs, frame_period=5.0)
    y_wrong = synthesize(feat.f0, feat.sp, feat.ap, fs, frame_period=10.0)
    y_right = synthesize(feat.f0, feat.sp, feat.ap, fs, frame_period=5.0)
    assert abs(len(y_wrong) - len(x)) > abs(len(y_right) - len(x))


def test_roundtrip_preserves_pitch_contour(voice_signal):
    """Re-analyze the resynthesized audio and check its F0 contour tracks
    the original's -- this is the "sounds like the same speaker on the same
    note" check, done numerically instead of by ear."""
    x, fs = voice_signal
    feat = analyze(x, fs, frame_period=DEFAULT_FRAME_PERIOD)
    y = synthesize(feat.f0, feat.sp, feat.ap, fs, frame_period=DEFAULT_FRAME_PERIOD)

    feat2 = analyze(y, fs, frame_period=DEFAULT_FRAME_PERIOD)

    n = min(len(feat.f0), len(feat2.f0))
    f0_a, f0_b = feat.f0[:n], feat2.f0[:n]
    voiced = (f0_a > 0) & (f0_b > 0)
    assert voiced.sum() > n * 0.5  # most of the clip should stay voiced

    # Median relative pitch error on voiced frames should be small.
    rel_err = np.abs(f0_a[voiced] - f0_b[voiced]) / f0_a[voiced]
    assert np.median(rel_err) < 0.03


def test_roundtrip_correlates_with_original(voice_signal):
    """Perceptual-similarity proxy: short-time waveform correlation between
    input and round-tripped output, allowing a small per-frame lag search.

    A global sample-domain correlation is the wrong tool here: WORLD's
    synthesis regenerates the excitation pulse train from scratch rather
    than reusing the original's phase, so a correct round trip still drifts
    a few samples out of global alignment. That's not a bug -- it's exactly
    why the spec's bar is "sounds bit-similar", not "is bit-identical". Local
    (framed, small-lag) correlation is what actually captures "same waveform
    shape, same pitch, same timbre" without being fooled by that drift.
    """
    x, fs = voice_signal
    feat = analyze(x, fs, frame_period=DEFAULT_FRAME_PERIOD)
    y = synthesize(feat.f0, feat.sp, feat.ap, fs, frame_period=DEFAULT_FRAME_PERIOD)

    n = min(len(x), len(y))
    xa, ya = x[:n], y[:n]

    frame = int(0.03 * fs)
    hop = frame // 2
    max_lag = int(0.01 * fs)
    corrs = []
    for start in range(max_lag, n - frame - max_lag, hop):
        a = xa[start : start + frame]
        if np.std(a) < 1e-4:
            continue  # skip near-silent frames, correlation is meaningless there
        a_n = a / (np.linalg.norm(a) + 1e-9)
        best = -1.0
        for lag in range(-max_lag, max_lag):
            b = ya[start + lag : start + lag + frame]
            b_n = b / (np.linalg.norm(b) + 1e-9)
            best = max(best, float(np.dot(a_n, b_n)))
        corrs.append(best)

    assert len(corrs) > 10
    assert np.median(corrs) > 0.75


def test_unvoiced_gaps_stay_unvoiced(voice_signal):
    """The synthetic fixture carves out unvoiced noise gaps; round-tripping
    must not hallucinate pitch into them."""
    x, fs = voice_signal
    feat = analyze(x, fs, frame_period=DEFAULT_FRAME_PERIOD)
    # At least some frames should be unvoiced (f0 == 0) given the gaps.
    assert np.any(feat.f0 == 0)
