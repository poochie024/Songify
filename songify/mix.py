"""Stage 10 -- Mix.

Duck the beat under the vocal, add slapback delay on the hook repeats
(repetition of the money phrase is the entire comedic engine of the
format, so the repeats need to feel deliberate, not accidental), and
normalize to streaming-platform loudness.
"""
from __future__ import annotations

import numpy as np


def _match_length(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) >= n:
        return x[:n]
    return np.pad(x, (0, n - len(x)))


def sidechain_duck(
    vocal: np.ndarray,
    beat: np.ndarray,
    fs: int,
    duck_db: float = 3.0,
    attack_ms: float = 10.0,
    release_ms: float = 150.0,
) -> np.ndarray:
    """Duck `beat` under `vocal` by up to `duck_db`, following the vocal's
    envelope. A simple envelope follower is enough here -- this isn't a
    mastering-grade sidechain compressor, it just needs to keep the beat
    from burying the joke."""
    n = min(len(vocal), len(beat))
    vocal = vocal[:n]
    beat = beat[:n]

    # Rectify + smooth to get an envelope, then normalize to [0, 1].
    rectified = np.abs(vocal)
    attack_n = max(1, int(attack_ms / 1000.0 * fs))
    release_n = max(1, int(release_ms / 1000.0 * fs))

    env = np.zeros(n)
    level = 0.0
    attack_coef = np.exp(-1.0 / attack_n)
    release_coef = np.exp(-1.0 / release_n)
    for i in range(n):
        target = rectified[i]
        coef = attack_coef if target > level else release_coef
        level = coef * level + (1 - coef) * target
        env[i] = level

    peak = env.max() if env.max() > 1e-9 else 1.0
    env_norm = env / peak

    duck_linear = 10 ** (-duck_db / 20.0)
    gain = 1.0 - env_norm * (1.0 - duck_linear)

    return beat * gain


def add_slapback_delay(
    audio: np.ndarray,
    fs: int,
    regions: list[tuple[float, float]],
    delay_ms: float = 120.0,
    decay: float = 0.35,
    n_echoes: int = 2,
) -> np.ndarray:
    """Add a short slapback/echo (ffmpeg's `aecho` in spirit, implemented
    directly here) only within the given [start, end) regions -- typically
    the hook repeats, so each repetition feels like a deliberate callback
    rather than noise."""
    out = audio.copy()
    delay_n = max(1, int(delay_ms / 1000.0 * fs))

    for start, end in regions:
        s = max(0, int(start * fs))
        e = min(len(audio), int(end * fs))
        if s >= e:
            continue
        segment = audio[s:e]
        echoed = segment.copy()
        for k in range(1, n_echoes + 1):
            shift = delay_n * k
            gain = decay**k
            if shift >= len(segment):
                continue
            echoed[shift:] += gain * segment[:-shift]
        out[s:e] = echoed

    return out


def measure_lufs(audio: np.ndarray, fs: int) -> float:
    import pyloudnorm as pyln

    meter = pyln.Meter(fs)
    return float(meter.integrated_loudness(audio))


def normalize_lufs(audio: np.ndarray, fs: int, target_lufs: float = -14.0) -> np.ndarray:
    """Normalize to `target_lufs` (platform-delivery default: -14 LUFS)."""
    import pyloudnorm as pyln

    if np.max(np.abs(audio)) < 1e-9:
        return audio  # silence, nothing to normalize

    meter = pyln.Meter(fs)
    current = meter.integrated_loudness(audio)
    if not np.isfinite(current):
        return audio  # pyloudnorm returns -inf for near-silent input
    normalized = pyln.normalize.loudness(audio, current, target_lufs)

    # Safety clip guard -- loudness normalization can occasionally push
    # peaks over 0dBFS depending on crest factor.
    peak = np.max(np.abs(normalized))
    if peak > 0.999:
        normalized = normalized / peak * 0.999
    return normalized


def mix_tracks(
    vocal: np.ndarray,
    beat: np.ndarray,
    fs: int,
    hook_regions: list[tuple[float, float]],
    duck_db: float = 3.0,
    target_lufs: float = -14.0,
) -> np.ndarray:
    """Full Stage 10 chain: duck the beat under the vocal, add slapback on
    the hook regions, sum, and normalize to delivery loudness."""
    n = max(len(vocal), len(beat))
    vocal = _match_length(vocal, n)
    beat = _match_length(beat, n)

    ducked_beat = sidechain_duck(vocal, beat, fs, duck_db=duck_db)
    vocal_with_echo = add_slapback_delay(vocal, fs, hook_regions)

    mixed = vocal_with_echo + ducked_beat
    peak = np.max(np.abs(mixed))
    if peak > 1.0:
        mixed = mixed / peak

    return normalize_lufs(mixed, fs, target_lufs=target_lufs)
