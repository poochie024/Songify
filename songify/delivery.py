"""Stage 12 -- Delivery.

Crop to 9:16 for short-form platforms, and burn in captions from the
Stage 2 transcript -- the hook phrase gets a larger/emphasized style every
time it repeats, since repetition of the money phrase is the format's
entire comedic engine (same rationale as the Stage 10 slapback delay).
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from .config import Word


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )


def _check_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        raise EnvironmentError("ffmpeg not found on PATH")


def crop_to_9x16(video_path: str | Path, out_path: str | Path, width: int = 1080, height: int = 1920) -> Path:
    """crop/scale/pad to a 9:16 frame, centered."""
    _check_ffmpeg()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height}"
    )
    _run(["ffmpeg", "-y", "-i", str(video_path), "-vf", vf, str(out_path)])
    return out_path


def _srt_timestamp(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int(round((seconds - int(seconds)) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def build_srt(words: list[Word], hook_phrase: str = "", group_gap: float = 0.6) -> str:
    """Group words into caption cards (a new card after `group_gap`
    seconds of silence), tagging cards that contain the hook phrase so the
    caller can style them larger/bolder when burning captions."""
    if not words:
        return ""

    groups: list[list[Word]] = [[words[0]]]
    for w in words[1:]:
        prev = groups[-1][-1]
        if w.start - prev.end > group_gap:
            groups.append([w])
        else:
            groups[-1].append(w)

    hook_words = set(hook_phrase.lower().split()) if hook_phrase else set()

    lines = []
    for i, group in enumerate(groups, start=1):
        start = group[0].start
        end = group[-1].end
        text = " ".join(w.word for w in group)
        is_hook = bool(hook_words) and hook_words.issubset(
            {w.word.lower().strip(".,!?") for w in group}
        )
        display = text.upper() if is_hook else text
        lines.append(f"{i}\n{_srt_timestamp(start)} --> {_srt_timestamp(end)}\n{display}\n")

    return "\n".join(lines)


def write_srt(words: list[Word], hook_phrase: str, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(build_srt(words, hook_phrase=hook_phrase))
    return out_path


def burn_captions(
    video_path: str | Path,
    srt_path: str | Path,
    out_path: str | Path,
    font_size: int = 42,
) -> Path:
    """Burn captions in with ffmpeg's `subtitles` filter. Hook lines are
    pre-uppercased in the .srt (see build_srt) so they read large/loud even
    though ffmpeg's subtitles filter doesn't do per-line font-size styling
    without a full ASS style file."""
    _check_ffmpeg()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    srt_path = Path(srt_path).resolve()
    style = f"FontSize={font_size},PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=2"
    _run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-vf",
            f"subtitles={srt_path}:force_style='{style}'",
            str(out_path),
        ]
    )
    return out_path


def deliver(
    video_path: str | Path,
    words: list[Word],
    hook_phrase: str,
    out_path: str | Path,
    tmp_dir: str | Path,
) -> Path:
    """Full Stage 12: crop to 9:16, then burn captions."""
    tmp_dir = Path(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    cropped = crop_to_9x16(video_path, tmp_dir / "cropped.mp4")
    srt_path = write_srt(words, hook_phrase, tmp_dir / "captions.srt")
    return burn_captions(cropped, srt_path, out_path)
