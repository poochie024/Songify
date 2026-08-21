"""Stage 6 -- Melody assignment.

Two modes:

  Mode A -- snap to scale (classic hard autotune / the T-Pain sound).
  For each voiced frame, round its pitch to the nearest note in the chosen
  key/scale. Preserves the natural speech contour; this is the dumbest
  possible melody and the first thing to get working end to end.

  Mode B -- imposed melody. Overrides Mode A on a sub-range (typically the
  hook) with flat per-word target pitches from the Stage 3 director.

Two rules apply to both modes and are enforced centrally here rather than
per-mode, so it's impossible to get them right in one mode and wrong in the
other:

  1. Only touch voiced frames (f0 > 0). Unvoiced frames are consonants and
     silence; forcing pitch onto them is the "grinding metal" failure mode.
  2. Portamento: ramp between target notes over ~30-50ms instead of jumping
     instantly. An instant jump is the "too robotic even for autotune" tell.
"""
from __future__ import annotations

import numpy as np

from .config import WordNote
from .scales import (
    freq_to_midi,
    midi_to_freq,
    nearest_scale_degree,
    degree_to_midi,
)

DEFAULT_PORTAMENTO_MS = 40.0


def snap_to_scale(f0: np.ndarray, key: str, scale: str) -> np.ndarray:
    """Mode A. Returns a new f0 array; unvoiced frames (f0 <= 0) pass
    through unchanged."""
    f0 = np.asarray(f0, dtype=np.float64)
    out = f0.copy()
    voiced = f0 > 0
    if not np.any(voiced):
        return out

    midi = freq_to_midi(f0[voiced])
    snapped = nearest_scale_degree(midi, key, scale)
    out[voiced] = midi_to_freq(snapped)
    return out


def impose_melody(
    f0: np.ndarray,
    t: np.ndarray,
    word_notes: list[WordNote],
    key: str,
    scale: str,
    octave: int = 4,
) -> np.ndarray:
    """Mode B. Writes a flat target pitch per word (mapped from its
    LLM-assigned scale degree) across the frames that word's timestamps
    cover. Frames outside any word_notes range are left untouched -- the
    caller typically fills those with snap_to_scale (Mode A) first and
    calls this second so it only overrides the hook."""
    f0 = np.asarray(f0, dtype=np.float64)
    out = f0.copy()

    for note in word_notes:
        target_midi = degree_to_midi(note.scale_degree, key, scale, octave=octave)
        target_hz = midi_to_freq(np.array(target_midi))
        in_range = (t >= note.start) & (t < note.end)
        voiced = in_range & (f0 > 0)
        out[voiced] = float(target_hz)

    return out


def apply_portamento(
    f0: np.ndarray,
    frame_period_ms: float,
    ramp_ms: float = DEFAULT_PORTAMENTO_MS,
) -> np.ndarray:
    """Smooth step changes in a (voiced-only) target pitch curve by ramping
    over `ramp_ms` in MIDI (log-pitch) space rather than jumping instantly.

    Operates in MIDI space so the ramp is perceptually linear (equal
    semitone steps per frame), not Hz-linear. Unvoiced frames (f0 <= 0) are
    treated as hard breaks: portamento never bridges across a consonant/
    silence gap, since that would smear pitch into frames Stage 6's other
    rule says must stay untouched.
    """
    f0 = np.asarray(f0, dtype=np.float64)
    out = f0.copy()
    ramp_frames = max(1, int(round(ramp_ms / frame_period_ms)))

    voiced = f0 > 0
    midi = np.full_like(f0, np.nan)
    midi[voiced] = freq_to_midi(f0[voiced])

    # Identify contiguous voiced runs; smooth transitions within each run.
    runs = _voiced_runs(voiced)
    for start, end in runs:
        seg = midi[start:end].copy()
        _smooth_step_changes(seg, ramp_frames)
        midi[start:end] = seg

    out[voiced] = midi_to_freq(midi[voiced])
    return out


def _voiced_runs(voiced: np.ndarray) -> list[tuple[int, int]]:
    runs = []
    n = len(voiced)
    i = 0
    while i < n:
        if voiced[i]:
            j = i
            while j < n and voiced[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def _smooth_step_changes(seg: np.ndarray, ramp_frames: int) -> None:
    """In-place: wherever `seg` (a contiguous voiced run, MIDI values)
    jumps between two held target notes, replace the jump with a linear
    ramp of length `ramp_frames` centered on the jump. Small numerical
    wobble (< 0.5 semitone, e.g. natural vibrato that Mode A already
    snapped) is not treated as a "step"."""
    n = len(seg)
    if n < 2:
        return
    diffs = np.diff(seg)
    step_idxs = np.where(np.abs(diffs) > 0.5)[0]  # index i means jump between seg[i]->seg[i+1]

    for i in step_idxs:
        before_val = seg[i]
        after_val = seg[i + 1]
        half = ramp_frames // 2
        lo = max(0, i - half + 1)
        hi = min(n, i + 1 + (ramp_frames - half))
        ramp_len = hi - lo
        if ramp_len <= 1:
            continue
        ramp = np.linspace(before_val, after_val, ramp_len)
        seg[lo:hi] = ramp
