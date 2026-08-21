"""Stage 5 -- Pitch analysis (pyworld).

`sp` is who it sounds like (spectral envelope / timbre). `f0` is what note
it's on. `ap` is breath/noise (aperiodicity). Stage 6 only ever touches f0.

The one rule that matters more than anything else in this file: whatever
frame_period you analyze with here must be the exact same frame_period
Stage 7 synthesizes with. A mismatch doesn't error -- it silently produces
audio at the wrong length and pitch.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyworld as pw
import soundfile as sf

DEFAULT_FRAME_PERIOD = 5.0  # ms


@dataclass
class WorldFeatures:
    f0: np.ndarray
    sp: np.ndarray
    ap: np.ndarray
    t: np.ndarray
    fs: int
    frame_period: float

    def save(self, path: str | Path) -> None:
        np.savez(
            str(path),
            f0=self.f0,
            sp=self.sp,
            ap=self.ap,
            t=self.t,
            fs=np.array(self.fs),
            frame_period=np.array(self.frame_period),
        )

    @classmethod
    def load(cls, path: str | Path) -> "WorldFeatures":
        d = np.load(str(path))
        return cls(
            f0=d["f0"],
            sp=d["sp"],
            ap=d["ap"],
            t=d["t"],
            fs=int(d["fs"]),
            frame_period=float(d["frame_period"]),
        )


def load_wav_mono_f64(path: str | Path) -> tuple[np.ndarray, int]:
    """Load a wav as float64 mono, the dtype pyworld expects."""
    x, fs = sf.read(str(path), always_2d=False)
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, fs


def analyze(
    x: np.ndarray, fs: int, frame_period: float = DEFAULT_FRAME_PERIOD
) -> WorldFeatures:
    """harvest -> stonemask -> cheaptrick -> d4c.

    harvest (not dio) for F0: it's slower but meaningfully more accurate,
    and accuracy here is the single biggest lever on whether the whole
    pipeline sounds like a voice or a fax machine.
    """
    x = np.ascontiguousarray(x, dtype=np.float64)
    f0, t = pw.harvest(x, fs, frame_period=frame_period)
    f0 = pw.stonemask(x, f0, t, fs)
    sp = pw.cheaptrick(x, f0, t, fs)
    ap = pw.d4c(x, f0, t, fs)
    return WorldFeatures(f0=f0, sp=sp, ap=ap, t=t, fs=fs, frame_period=frame_period)


def analyze_file(
    wav_path: str | Path, frame_period: float = DEFAULT_FRAME_PERIOD
) -> WorldFeatures:
    x, fs = load_wav_mono_f64(wav_path)
    return analyze(x, fs, frame_period=frame_period)
