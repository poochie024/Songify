"""Music-theory helpers: MIDI<->Hz conversion and scale snapping.

Stage 6 (melody assignment) is the only real consumer of this module, but
it's kept standalone since Stage 3 (director) also needs to validate that
an LLM-proposed key/scale/scale_degree are within the vocabulary we support.
"""
from __future__ import annotations

import numpy as np

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Enharmonic aliases so "Eb" and "D#" both resolve.
_ALIASES = {
    "DB": "C#", "EB": "D#", "GB": "F#", "AB": "G#", "BB": "A#",
    "CB": "B", "FB": "E", "E#": "F", "B#": "C",
}

# Interval patterns in semitones from the root, one full pattern = one octave.
SCALES = {
    "major": [0, 2, 4, 5, 7, 9, 11],
    "minor": [0, 2, 3, 5, 7, 8, 10],  # natural minor
    "harmonic_minor": [0, 2, 3, 5, 7, 8, 11],
    "dorian": [0, 2, 3, 5, 7, 9, 10],
    "mixolydian": [0, 2, 4, 5, 7, 9, 10],
    "major_pentatonic": [0, 2, 4, 7, 9],
    "minor_pentatonic": [0, 3, 5, 7, 10],
    "chromatic": list(range(12)),
}


def normalize_key(key: str) -> str:
    """Map a free-text key name ("D", "d", "Eb", "D#4") to a canonical
    pitch-class name from NOTE_NAMES."""
    k = key.strip().upper()
    # Strip a trailing octave digit if the LLM hands us e.g. "D4".
    if k and k[-1].isdigit():
        k = k[:-1]
    k = k.replace("♯", "#").replace("♭", "B")
    if k in _ALIASES:
        k = _ALIASES[k]
    if k not in NOTE_NAMES:
        raise ValueError(f"Unrecognized key: {key!r}")
    return k


def normalize_scale(scale: str) -> str:
    s = scale.strip().lower().replace(" ", "_").replace("-", "_")
    aliases = {
        "natural_minor": "minor",
        "aeolian": "minor",
        "ionian": "major",
        "min_pentatonic": "minor_pentatonic",
        "maj_pentatonic": "major_pentatonic",
    }
    s = aliases.get(s, s)
    if s not in SCALES:
        raise ValueError(f"Unrecognized scale: {scale!r}. Known: {sorted(SCALES)}")
    return s


def key_root_midi(key: str) -> int:
    """Pitch class (0-11) of a key name, C=0."""
    return NOTE_NAMES.index(normalize_key(key))


def freq_to_midi(f0: np.ndarray) -> np.ndarray:
    """Hz -> MIDI note number (float). 0 or negative input -> -inf, caller
    must mask those out (they're unvoiced frames)."""
    f0 = np.asarray(f0, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        midi = 69.0 + 12.0 * np.log2(f0 / 440.0)
    return midi


def midi_to_freq(midi: np.ndarray) -> np.ndarray:
    midi = np.asarray(midi, dtype=np.float64)
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def scale_pitch_classes(key: str, scale: str) -> list[int]:
    """Absolute pitch classes (0-11) belonging to `key`/`scale`."""
    root = key_root_midi(key)
    intervals = SCALES[normalize_scale(scale)]
    return sorted({(root + i) % 12 for i in intervals})


def nearest_scale_degree(midi: np.ndarray, key: str, scale: str) -> np.ndarray:
    """Snap each MIDI value to the nearest note in `key`/`scale`, keeping it
    in roughly the same octave. Vectorized; NaN in -> NaN out (so the caller
    can pass an array with unvoiced frames pre-masked to NaN and get them
    back untouched, or mask afterwards using f0 > 0).
    """
    midi = np.asarray(midi, dtype=np.float64)
    pcs = scale_pitch_classes(key, scale)
    out = np.full_like(midi, np.nan)

    valid = np.isfinite(midi)
    if not np.any(valid):
        return out

    m = midi[valid]
    # Candidate pitches: every pitch class in every octave spanning the
    # input range (padded by one octave each side).
    lo = int(np.floor(m.min())) - 12
    hi = int(np.ceil(m.max())) + 12
    candidates = np.array(
        [n for n in range(lo, hi + 1) if n % 12 in pcs], dtype=np.float64
    )
    if candidates.size == 0:
        out[valid] = m
        return out

    # For each input value, nearest candidate (candidates is small, so a
    # dense distance matrix is fine even for a few thousand frames).
    idx = np.argmin(np.abs(m[:, None] - candidates[None, :]), axis=1)
    out[valid] = candidates[idx]
    return out


def degree_to_midi(scale_degree: int, key: str, scale: str, octave: int = 4) -> float:
    """Map an LLM-assigned scale degree (0-based, may exceed len(scale) to
    reach into the next octave, may be negative) to an absolute MIDI note
    centered around `octave` (octave 4 == MIDI 60-71, middle C = 60)."""
    intervals = SCALES[normalize_scale(scale)]
    root = key_root_midi(key)
    n = len(intervals)
    octave_shift, degree_in_scale = divmod(scale_degree, n)
    semitone = intervals[degree_in_scale]
    base_midi = 12 * (octave + 1) + root  # MIDI 0 = C-1
    return float(base_midi + semitone + 12 * octave_shift)
