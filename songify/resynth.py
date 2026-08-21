"""Stage 7 -- Resynthesis (pyworld).

If this sounds like the original speaker singing badly, we've succeeded.
If it sounds like a different person, `sp` got modified somewhere it
shouldn't have -- that bug lives upstream of this file, in Stage 6.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyworld as pw
import soundfile as sf

from .pitch import WorldFeatures, DEFAULT_FRAME_PERIOD


def synthesize(
    f0: np.ndarray,
    sp: np.ndarray,
    ap: np.ndarray,
    fs: int,
    frame_period: float = DEFAULT_FRAME_PERIOD,
) -> np.ndarray:
    y = pw.synthesize(
        np.ascontiguousarray(f0, dtype=np.float64),
        np.ascontiguousarray(sp, dtype=np.float64),
        np.ascontiguousarray(ap, dtype=np.float64),
        fs,
        frame_period,
    )
    return y


def synthesize_features(feat: WorldFeatures, f0_override: np.ndarray | None = None) -> np.ndarray:
    """Convenience: synthesize from a WorldFeatures bundle, optionally with
    a replacement f0 curve (Stage 6 output) instead of feat.f0. sp/ap and
    frame_period always come from the original analysis -- only f0 changes."""
    f0 = feat.f0 if f0_override is None else f0_override
    if f0.shape != feat.f0.shape:
        raise ValueError(
            f"f0_override shape {f0.shape} != analyzed f0 shape {feat.f0.shape}. "
            "This almost always means a frame_period mismatch between "
            "Stage 5 analysis and whatever produced f0_override."
        )
    return synthesize(f0, feat.sp, feat.ap, feat.fs, feat.frame_period)


def save_wav(y: np.ndarray, fs: int, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), y, fs)
    return path
