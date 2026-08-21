"""Stage 9 -- Backing track.

v1 is a folder of royalty-free loops tagged by key and BPM, not a
generative model -- a good loop library gets 90% of the way there for a
fraction of the effort. Select by matching the director's chosen key,
transpose with Rubber Band if the mismatch is within +/-3 semitones,
otherwise fall back to a closer-matching loop instead of stretching it
into mush.

Layering convention: drums always play under the whole track; bass comes
in on the hook; pad sits underneath everything.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .scales import key_root_midi

LoopType = str  # "drums" | "bass" | "pad"


@dataclass
class LoopInfo:
    path: str
    key: str
    bpm: float
    type: LoopType

    @classmethod
    def from_dict(cls, d: dict) -> "LoopInfo":
        return cls(path=d["path"], key=d["key"], bpm=float(d["bpm"]), type=d["type"])


def load_manifest(manifest_path: str | Path) -> list[LoopInfo]:
    """manifest.json: a flat list of {path, key, bpm, type} relative to the
    manifest's own directory. See loops/README.md for the schema."""
    manifest_path = Path(manifest_path)
    with open(manifest_path) as f:
        raw = json.load(f)
    base_dir = manifest_path.parent
    loops = []
    for d in raw:
        loop = LoopInfo.from_dict(d)
        loop.path = str((base_dir / loop.path).resolve())
        loops.append(loop)
    return loops


def _semitone_distance(key_a: str, key_b: str) -> int:
    a, b = key_root_midi(key_a), key_root_midi(key_b)
    diff = (a - b) % 12
    return min(diff, 12 - diff)


def select_loop(
    loops: list[LoopInfo],
    loop_type: LoopType,
    key: str,
    bpm: float,
    max_transpose_semitones: int = 3,
    bpm_tolerance: float = 8.0,
) -> tuple[Optional[LoopInfo], int]:
    """Pick the best-matching loop of `loop_type` for `key`/`bpm`.

    Returns (loop, semitone_shift). semitone_shift is the transposition to
    apply (0 if it's already in the right key). Loops within
    `max_transpose_semitones` of the target key are preferred over an
    exact-key loop at a worse BPM; loops further than that are simply not
    eligible for transposition and are ranked purely on key/bpm closeness
    (i.e. we pick a *closer* loop rather than stretch a distant one into
    mush, per the spec).
    """
    candidates = [l for l in loops if l.type == loop_type]
    if not candidates:
        return None, 0

    def score(loop: LoopInfo) -> tuple[int, float, int]:
        semis = _semitone_distance(key, loop.key)
        eligible_semis = semis if semis <= max_transpose_semitones else 999
        bpm_diff = abs(loop.bpm - bpm)
        return (eligible_semis, bpm_diff, semis)

    best = min(candidates, key=score)
    semis = _semitone_distance(key, best.key)
    shift = semis if semis <= max_transpose_semitones else 0
    # Determine sign of the shift (up or down) toward the nearer direction.
    if shift != 0:
        a, b = key_root_midi(key), key_root_midi(best.key)
        up = (a - b) % 12
        down = -((b - a) % 12)
        shift = up if abs(up) <= abs(down) else down
    return best, shift


def load_and_prepare_loop(
    loop: LoopInfo, semitone_shift: int, target_bpm: float, target_duration: float
) -> tuple[np.ndarray, int]:
    """Load a loop file, pitch-shift it if needed, time-stretch it to the
    target BPM, and loop/trim it to target_duration seconds."""
    import soundfile as sf
    import pyrubberband as pyrb

    x, fs = sf.read(loop.path, always_2d=False)
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)

    if semitone_shift != 0:
        x = pyrb.pitch_shift(x, fs, semitone_shift)

    if abs(loop.bpm - target_bpm) > 1e-6:
        ratio = loop.bpm / target_bpm  # speed factor to feed rubberband
        x = pyrb.time_stretch(x, fs, ratio)

    x = _loop_to_length(x, fs, target_duration)
    return x, fs


def _loop_to_length(x: np.ndarray, fs: int, duration: float) -> np.ndarray:
    n_target = int(round(duration * fs))
    if len(x) == 0:
        return np.zeros(n_target)
    n_repeats = int(np.ceil(n_target / len(x)))
    tiled = np.tile(x, n_repeats)
    return tiled[:n_target]


def build_backing_track(
    loops: list[LoopInfo],
    key: str,
    bpm: float,
    total_duration: float,
    hook_start: float,
    hook_end: float,
    fs_out: Optional[int] = None,
) -> tuple[np.ndarray, int]:
    """Layer drums (always), bass (hook only), pad (always) into one
    backing bed. Returns (audio, fs)."""
    layers: list[np.ndarray] = []
    fs_common = fs_out

    drums, bass, pad = (
        select_loop(loops, "drums", key, bpm),
        select_loop(loops, "bass", key, bpm),
        select_loop(loops, "pad", key, bpm),
    )

    def add_layer(selection, gain: float, mask_fn=None):
        nonlocal fs_common
        loop, shift = selection
        if loop is None:
            return
        audio, fs = load_and_prepare_loop(loop, shift, bpm, total_duration)
        if fs_common is None:
            fs_common = fs
        elif fs != fs_common:
            import pyrubberband as pyrb

            audio = pyrb.time_stretch(audio, fs, fs / fs_common)
        if mask_fn is not None:
            audio = mask_fn(audio, fs_common)
        layers.append(audio * gain)

    def hook_only_mask(audio: np.ndarray, fs: int) -> np.ndarray:
        out = np.zeros_like(audio)
        s = max(0, int(hook_start * fs))
        e = min(len(audio), int(hook_end * fs))
        out[s:e] = audio[s:e]
        return out

    add_layer(drums, gain=0.9)
    add_layer(bass, gain=0.8, mask_fn=hook_only_mask)
    add_layer(pad, gain=0.5)

    if not layers:
        fs_common = fs_common or 44100
        return np.zeros(int(total_duration * fs_common)), fs_common

    max_len = max(len(l) for l in layers)
    mix = np.zeros(max_len)
    for l in layers:
        mix[: len(l)] += l

    peak = np.max(np.abs(mix)) if mix.size else 0.0
    if peak > 1.0:
        mix /= peak

    return mix, fs_common
