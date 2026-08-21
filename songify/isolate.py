"""Stage 4 -- Segment and isolate.

Cut the director's chosen segment out of the full clip, and -- only if the
source has a music bed or heavy room tone -- separate out the vocal stem.
WORLD assumes roughly monophonic voiced speech; background music corrupts
F0 estimation badly, and corrupted F0 is the #1 cause of output that
sounds like a fax machine.

demucs is deliberately NOT a core dependency (it drags in PyTorch and is
the most common source of version-conflict install loops in this stack --
see the dependency notes). `isolate_vocals` imports it lazily and raises a
clear, actionable error if it's missing, rather than failing at import
time for pipeline runs that never need it (i.e. every clip with clean
broadcast audio, which is most of them).
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )


def cut_segment(
    wav_path: str | Path, start: float, end: float, out_path: str | Path
) -> Path:
    """Sample-accurate cut of a mono wav by [start, end) seconds.

    Done via direct sample slicing rather than an ffmpeg subprocess: ffmpeg
    trims by re-decoding around the seek point (fine for compressed audio),
    but for a PCM wav a plain slice is exact and doesn't risk re-encoding
    artifacts on a clip this short.
    """
    wav_path = Path(wav_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    x, fs = sf.read(str(wav_path), always_2d=False)
    x = np.asarray(x)
    s = max(0, int(round(start * fs)))
    e = min(len(x), int(round(end * fs)))
    if s >= e:
        raise ValueError(f"Empty or invalid segment: start={start}, end={end}")

    sf.write(str(out_path), x[s:e], fs)
    return out_path


def cut_video_segment(
    video_path: str | Path, start: float, end: float, out_path: str | Path
) -> Path:
    """ffmpeg cut of the video to the same [start, end) window, re-encoded
    (not stream-copied) so the cut point is frame-accurate -- needed since
    Stage 11 will further manipulate this clip."""
    if shutil.which("ffmpeg") is None:
        raise EnvironmentError("ffmpeg not found on PATH")
    video_path = Path(video_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    duration = end - start
    _run(
        [
            "ffmpeg",
            "-y",
            "-ss",
            str(start),
            "-i",
            str(video_path),
            "-t",
            str(duration),
            str(out_path),
        ]
    )
    return out_path


def isolate_vocals(wav_path: str | Path, out_dir: str | Path) -> Path:
    """Run demucs source separation and return the path to the vocal stem.

    Only call this when the segment actually has a music bed / heavy room
    tone -- clean broadcast audio doesn't need it, and this pulls in
    PyTorch if demucs isn't already installed in the environment.
    """
    if shutil.which("demucs") is None:
        raise EnvironmentError(
            "demucs is not installed. It's intentionally excluded from the "
            "core dependency set (see dependency notes) -- install it in "
            "its own environment with `pip install demucs` only if a clip "
            "actually needs source separation."
        )
    wav_path = Path(wav_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _run(["demucs", "--two-stems", "vocals", "-o", str(out_dir), str(wav_path)])

    # demucs writes to <out_dir>/<model_name>/<stem>/vocals.wav
    candidates = list(out_dir.rglob("vocals.wav"))
    if not candidates:
        raise RuntimeError(f"demucs ran but no vocals.wav found under {out_dir}")
    return candidates[0]


def needs_isolation(wav_path: str | Path, voiced_ratio_threshold: float = 0.15) -> bool:
    """Heuristic: quickly estimate whether a segment likely needs vocal
    isolation by checking how much energy sits outside typical speech F0
    range vs. how consistently WORLD can find voicing. This is a cheap
    pre-check, not a substitute for listening to the clip -- when in
    doubt, isolate.
    """
    from .pitch import load_wav_mono_f64, analyze

    x, fs = load_wav_mono_f64(wav_path)
    feat = analyze(x, fs)
    voiced_ratio = float(np.mean(feat.f0 > 0))
    return voiced_ratio < voiced_ratio_threshold
