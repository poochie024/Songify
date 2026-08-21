"""Build-order step 3 (part 1): Stage 8 -- rhythm/quantization."""
from __future__ import annotations

import numpy as np
import pytest

from songify.config import Word
from songify.rhythm import (
    beat_grid,
    nearest_grid_time,
    compute_quantization_plan,
    render_quantized_audio,
)


def test_beat_grid_spacing():
    grid = beat_grid(bpm=120, duration=2.0, subdivision=4)
    # 120bpm -> beat = 0.5s, 16th note = 0.125s
    diffs = np.diff(grid)
    assert np.allclose(diffs, 0.125)


def test_nearest_grid_time():
    grid = beat_grid(bpm=120, duration=2.0, subdivision=4)
    assert np.isclose(nearest_grid_time(0.13, grid), 0.125)
    assert np.isclose(nearest_grid_time(0.05, grid), 0.0)


def test_quantization_plan_onsets_land_on_grid():
    # Gaps are large enough relative to the grid that no ratio clamping
    # kicks in -- see test_quantization_plan_clamps_extreme_stretch below
    # for the case where a too-tight gap forces a bounded (off-grid) stretch
    # instead of blowing up the audio.
    words = [
        Word(word="the", start=0.10, end=0.30),
        Word(word="circumstantial", start=0.60, end=1.20),
        Word(word="evidence", start=1.50, end=1.90),
    ]
    plan = compute_quantization_plan(words, bpm=120, subdivision=4)
    grid = beat_grid(bpm=120, duration=3.0, subdivision=4, offset=words[0].start)

    # Word segments are every other entry (gap, word, gap, word, ...) --
    # collect the segments whose orig_start/orig_end matches a word exactly.
    word_spans = {(w.start, w.end) for w in words}
    word_segments = [s for s in plan if (s.orig_start, s.orig_end) in word_spans]
    assert len(word_segments) == len(words)

    for seg in word_segments:
        nearest = nearest_grid_time(seg.target_start, grid)
        assert abs(seg.target_start - nearest) < 1e-6


def test_quantization_plan_clamps_extreme_stretch():
    """When a gap is too tight for its onsets' grid positions to line up
    without an extreme stretch, the ratio is clamped rather than applying
    whatever ratio the raw grid math would otherwise demand (a 0.1x
    compression is exactly the kind of stretch that turns into rubberband
    mush). The clamp can push the following onset off-grid -- that's a
    deliberate tradeoff, not a bug, and this test documents it."""
    words = [
        Word(word="the", start=0.10, end=0.22),
        Word(word="circumstantial", start=0.48, end=1.10),
        Word(word="evidence", start=1.15, end=1.60),  # tight 0.05s gap after "circumstantial"
    ]
    plan = compute_quantization_plan(words, bpm=120, subdivision=4, min_stretch_ratio=0.65, max_stretch_ratio=1.6)

    word_spans = {(w.start, w.end) for w in words}
    gap_segments = [s for s in plan if (s.orig_start, s.orig_end) not in word_spans]
    tight_gap = next(s for s in gap_segments if s.orig_start == 1.10 and s.orig_end == 1.15)
    assert tight_gap.stretch_ratio == pytest.approx(0.65, abs=1e-6)


def test_quantization_plan_preserves_word_durations():
    """Only the gaps stretch; each word's own internal duration should be
    left alone so its formants/consonants aren't warped by quantization."""
    words = [
        Word(word="a", start=0.0, end=0.30),
        Word(word="b", start=0.62, end=1.00),
    ]
    plan = compute_quantization_plan(words, bpm=100, subdivision=4)
    word_spans = {(w.start, w.end): w.end - w.start for w in words}
    for seg in plan:
        key = (seg.orig_start, seg.orig_end)
        if key in word_spans:
            target_dur = seg.target_end - seg.target_start
            assert np.isclose(target_dur, word_spans[key], atol=1e-6)


def test_quantization_plan_target_onsets_monotonic():
    words = [
        Word(word="x", start=0.0, end=0.1),
        Word(word="y", start=0.11, end=0.2),  # very close together
        Word(word="z", start=0.9, end=1.1),
    ]
    plan = compute_quantization_plan(words, bpm=140, subdivision=4)
    starts = [s.target_start for s in plan]
    assert all(b >= a for a, b in zip(starts, starts[1:]))


def test_render_quantized_audio_changes_length_and_stays_finite(voice_signal):
    x, fs = voice_signal
    # Fabricate word boundaries loosely aligned with the fixture's duration.
    words = [
        Word(word="a", start=0.1, end=0.5),
        Word(word="b", start=0.9, end=1.3),
        Word(word="c", start=1.5, end=1.9),
    ]
    plan = compute_quantization_plan(words, bpm=90, subdivision=4, clip_duration=len(x) / fs)
    y = render_quantized_audio(x, fs, plan)

    assert len(y) > 0
    assert np.all(np.isfinite(y))
    assert np.max(np.abs(y)) <= 2.0  # sane amplitude, no blow-up


def test_quantization_plan_without_clip_duration_drops_trailing_audio():
    """Regression/documentation test: without clip_duration, the plan has
    no way to know anything exists after words[-1].end, so that audio is
    invisible to render_quantized_audio and gets silently dropped. This is
    the exact bug that truncated an early end-to-end smoke test to 1.4s out
    of a 2.0s clip -- see the fixed behavior in the tests below, which all
    pass clip_duration. (Lead-in audio before the first word is preserved
    either way -- the first word's onset is the grid anchor and never
    moves, so that segment doesn't depend on knowing the clip's length.)"""
    words = [
        Word(word="circumstantial", start=0.2, end=0.9),
        Word(word="evidence", start=1.0, end=1.6),
    ]
    plan = compute_quantization_plan(words, bpm=100)  # no clip_duration
    assert plan[0].orig_start == pytest.approx(0.0)  # lead-in: preserved
    assert plan[-1].orig_end == pytest.approx(1.6)  # trail-out: NOT preserved


def test_quantization_plan_preserves_lead_in_audio():
    """Audio before the first word must appear in the plan, unstretched --
    the first word's onset is the grid anchor, so it never moves, which
    means nothing before it needs to stretch either."""
    words = [
        Word(word="circumstantial", start=0.2, end=0.9),
        Word(word="evidence", start=1.0, end=1.6),
    ]
    plan = compute_quantization_plan(words, bpm=100, clip_duration=2.0)
    assert plan[0].orig_start == pytest.approx(0.0)
    assert plan[0].orig_end == pytest.approx(0.2)
    assert plan[0].target_start == pytest.approx(0.0)
    assert plan[0].stretch_ratio == pytest.approx(1.0)


def test_quantization_plan_preserves_trail_out_audio():
    """Audio after the last word must appear in the plan too, appended
    unstretched onto wherever the quantized last word ends up."""
    words = [
        Word(word="circumstantial", start=0.2, end=0.9),
        Word(word="evidence", start=1.0, end=1.6),
    ]
    plan = compute_quantization_plan(words, bpm=100, clip_duration=2.0)
    trail = plan[-1]
    assert trail.orig_start == pytest.approx(1.6)
    assert trail.orig_end == pytest.approx(2.0)
    assert trail.stretch_ratio == pytest.approx(1.0)
    # And it should pick up exactly where the last word's segment left off.
    assert trail.target_start == pytest.approx(plan[-2].target_end)


def test_render_quantized_audio_with_clip_duration_preserves_full_length(voice_signal):
    """End-to-end: with clip_duration passed, rendering must not drop any
    audio -- output duration should track the original clip's duration
    (modulo the internal gap stretching), not just the word-covered span."""
    x, fs = voice_signal
    clip_duration = len(x) / fs
    words = [
        Word(word="a", start=0.3, end=0.6),
        Word(word="b", start=1.0, end=1.3),
    ]
    plan_with_edges = compute_quantization_plan(words, bpm=90, clip_duration=clip_duration)
    plan_without_edges = compute_quantization_plan(words, bpm=90)

    y_with_edges = render_quantized_audio(x, fs, plan_with_edges)
    y_without_edges = render_quantized_audio(x, fs, plan_without_edges)

    # The version that knows the clip's real length must render
    # meaningfully more audio than the version that doesn't (which drops
    # everything outside [words[0].start, words[-1].end]).
    assert len(y_with_edges) > len(y_without_edges)
    # A little length loss is expected and fine -- render_quantized_audio
    # crossfades every segment join to avoid clicks, which trims a few ms
    # per join (here: lead-in/word/gap/word/trail-out = 4 joins). That's a
    # deliberate quality tradeoff, not the bug this test guards against.
    assert abs(len(y_with_edges) / fs - clip_duration) < 0.15
