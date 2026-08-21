"""Stage 8 -- Rhythm and quantization.

This is what separates "a song" from "a pitched voice." Pick a BPM, lay
down a beat grid, and time-stretch each word so its onset lands on the
nearest grid position. We use Rubber Band (via pyrubberband) rather than
naive resampling because Rubber Band preserves formants under time-stretch
-- WORLD's synthesis doesn't do that for free, and naive resampling gives
you chipmunk artifacts on any segment stretched short.

The cumulative stretch factor per segment is tracked and returned so Stage
11 can apply the same time-warp to the video (or decide to jump-cut instead
of trying to match it exactly).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .config import Word


@dataclass
class StretchSegment:
    """One (possibly stretched) span of audio in the OUTPUT timeline, with
    provenance back to the original timeline for Stage 11."""

    orig_start: float
    orig_end: float
    target_start: float
    target_end: float

    @property
    def stretch_ratio(self) -> float:
        """output_duration / input_duration. >1 = slowed down, <1 = sped up."""
        orig_dur = self.orig_end - self.orig_start
        if orig_dur <= 0:
            return 1.0
        return (self.target_end - self.target_start) / orig_dur


def beat_grid(bpm: float, duration: float, subdivision: int = 4, offset: float = 0.0) -> np.ndarray:
    """Grid positions (seconds) at `subdivision`-th notes, from `offset`
    through `duration`. subdivision=4 => 16th notes at a 4/4 bpm (beat is a
    quarter note, so quarter/4 = sixteenth)."""
    beat_dur = 60.0 / bpm
    step = beat_dur / subdivision
    n_steps = int(np.ceil((duration - offset) / step)) + 1
    return offset + step * np.arange(n_steps)


def nearest_grid_time(t: float, grid: np.ndarray) -> float:
    idx = int(np.argmin(np.abs(grid - t)))
    return float(grid[idx])


def compute_quantization_plan(
    words: list[Word],
    bpm: float,
    subdivision: int = 4,
    max_stretch_ratio: float = 1.6,
    min_stretch_ratio: float = 0.65,
    clip_duration: Optional[float] = None,
) -> list[StretchSegment]:
    """Build a piecewise mapping from the original timeline to a
    beat-quantized one: each word's ONSET is snapped to the nearest grid
    line, and the audio between consecutive onsets is stretched/compressed
    to make that hold, while each word's own internal duration is left
    alone (only the gap preceding it breathes).

    Extreme ratios are clamped (min/max_stretch_ratio) -- a word that's
    already almost on the beat shouldn't get warped by a stray outlier
    elsewhere, and a huge stretch is where Rubber Band starts introducing
    its own artifacts.

    `clip_duration` (the actual length, in seconds, of the audio this plan
    will be rendered against) matters more than it looks: the plan below
    only anchors onsets between the first and last word. Without knowing
    the clip's real length, any audio before the first transcribed word
    (lead-in silence, a breath) or after the last one (line-ending decay,
    reverb tail) falls outside every segment -- and render_quantized_audio
    only renders what's in the plan, so that audio is silently dropped,
    not just left unstretched. Pass it whenever you have it (you almost
    always do -- it's `len(audio) / fs`).
    """
    if not words:
        if clip_duration is not None and clip_duration > 0:
            return [StretchSegment(0.0, clip_duration, 0.0, clip_duration)]
        return []

    total_duration = words[-1].end + 1.0
    grid = beat_grid(bpm, total_duration, subdivision=subdivision, offset=words[0].start)

    onsets = [w.start for w in words]
    ends = [w.end for w in words]
    target_onsets = [nearest_grid_time(o, grid) for o in onsets]

    # Enforce monotonic target onsets (grid snapping could otherwise cause
    # two close words to collide onto the same grid line).
    for i in range(1, len(target_onsets)):
        min_gap = 0.02  # 20ms floor between word onsets
        if target_onsets[i] <= target_onsets[i - 1]:
            target_onsets[i] = target_onsets[i - 1] + min_gap

    segments: list[StretchSegment] = []

    # Lead-in: whatever comes before the first word (silence, a breath).
    # The grid is anchored at words[0].start (see `offset=` above), so
    # target_onsets[0] == onsets[0] exactly by construction -- the first
    # word never moves, which means this segment never needs stretching.
    # It still has to be a segment, though, or render_quantized_audio has
    # nothing telling it this audio exists at all.
    if onsets[0] > 1e-9:
        segments.append(StretchSegment(0.0, onsets[0], 0.0, target_onsets[0]))

    cursor_target = target_onsets[0]
    for i, w in enumerate(words):
        orig_start = onsets[i]
        orig_end = ends[i]
        target_start = target_onsets[i]

        word_dur = orig_end - orig_start
        target_end = target_start + word_dur
        segments.append(StretchSegment(orig_start, orig_end, target_start, target_end))

        if i + 1 < len(words):
            gap_orig_start = orig_end
            gap_orig_end = onsets[i + 1]
            gap_target_start = target_end
            gap_target_end = target_onsets[i + 1]

            ratio = 1.0
            gap_orig_dur = gap_orig_end - gap_orig_start
            gap_target_dur = gap_target_end - gap_target_start
            if gap_orig_dur > 1e-6:
                ratio = gap_target_dur / gap_orig_dur
                ratio = float(np.clip(ratio, min_stretch_ratio, max_stretch_ratio))
                gap_target_end = gap_target_start + gap_orig_dur * ratio
                # Re-clamp downstream onsets to keep the chain consistent.
                shift = gap_target_end - target_onsets[i + 1]
                if abs(shift) > 1e-9:
                    for j in range(i + 1, len(target_onsets)):
                        target_onsets[j] += shift

            segments.append(
                StretchSegment(gap_orig_start, gap_orig_end, gap_target_start, gap_target_end)
            )
        cursor_target = target_end

    # Trail-out: whatever comes after the last word, appended unstretched
    # (there's no next word onset to anchor a ratio against, and there's
    # no reason to guess one -- keep it 1:1 rather than invent a stretch).
    if clip_duration is not None and clip_duration > ends[-1] + 1e-9:
        trail_orig_dur = clip_duration - ends[-1]
        last_target_end = segments[-1].target_end
        segments.append(
            StretchSegment(
                ends[-1], clip_duration, last_target_end, last_target_end + trail_orig_dur
            )
        )

    return segments


def render_quantized_audio(
    x: np.ndarray, fs: int, plan: list[StretchSegment], crossfade_ms: float = 8.0
) -> np.ndarray:
    """Apply the quantization plan to a mono audio buffer using Rubber
    Band per segment, then stitch with a short crossfade to avoid clicks at
    segment boundaries."""
    import pyrubberband as pyrb

    if not plan:
        return x.copy()

    crossfade_n = int(crossfade_ms / 1000.0 * fs)
    rendered_segments = []
    for seg in plan:
        s = max(0, int(round(seg.orig_start * fs)))
        e = min(len(x), int(round(seg.orig_end * fs)))
        chunk = x[s:e]
        if len(chunk) == 0:
            rendered_segments.append(chunk)
            continue
        ratio = seg.stretch_ratio
        if abs(ratio - 1.0) < 1e-3:
            stretched = chunk
        else:
            stretched = pyrb.time_stretch(chunk, fs, 1.0 / ratio)
        rendered_segments.append(stretched)

    return _crossfade_concat(rendered_segments, crossfade_n)


def _crossfade_concat(chunks: list[np.ndarray], crossfade_n: int) -> np.ndarray:
    if not chunks:
        return np.zeros(0)
    out = chunks[0].copy()
    for chunk in chunks[1:]:
        if len(chunk) == 0:
            continue
        n = min(crossfade_n, len(out), len(chunk))
        if n <= 0:
            out = np.concatenate([out, chunk])
            continue
        fade_out = np.linspace(1.0, 0.0, n)
        fade_in = np.linspace(0.0, 1.0, n)
        head = out[:-n] if n < len(out) else np.zeros(0)
        overlap = out[-n:] * fade_out + chunk[:n] * fade_in
        tail = chunk[n:]
        out = np.concatenate([head, overlap, tail])
    return out
