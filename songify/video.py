"""Stage 11 -- Video remux.

Stage 8 time-stretched the audio, so the original video no longer matches
it. Two options, per the spec:

  1. Apply the same stretch to the video via ffmpeg's `setpts`, using the
     cumulative factors from Stage 8. Preserves lip sync; looks slightly
     slow-mo in places.
  2. Jump-cut: loop/cut short video segments to fill the stretched audio's
     new duration. Loses lip sync, but reads as a stylistic choice instead
     of a bug -- this is closer to what the Gregory Brothers actually did,
     and it's the RECOMMENDED default here. Lip sync is unrecoverable at
     the stretch ratios Stage 8 produces anyway.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from .rhythm import StretchSegment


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


def stretch_video_setpts(
    video_path: str | Path, plan: list[StretchSegment], out_path: str | Path
) -> Path:
    """Option 1: apply each segment's stretch_ratio to the video via
    `setpts`, then concat. Preserves lip sync at the cost of visible
    slow-motion/fast-motion on heavily stretched segments."""
    _check_ffmpeg()
    video_path = Path(video_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not plan:
        shutil.copy(video_path, out_path)
        return out_path

    tmp_dir = out_path.parent / f".{out_path.stem}_setpts_parts"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    part_paths = []

    try:
        for i, seg in enumerate(plan):
            part_path = tmp_dir / f"part_{i:04d}.mp4"
            duration = seg.orig_end - seg.orig_start
            if duration <= 0:
                continue
            setpts_factor = seg.stretch_ratio  # setpts multiplies PTS by this
            _run(
                [
                    "ffmpeg",
                    "-y",
                    # -ss/-t as INPUT options (before -i): trim source frames
                    # to this window. Placed after -i they'd instead cap the
                    # OUTPUT duration in the post-setpts (stretched) timeline,
                    # truncating the very stretch we're trying to apply.
                    "-ss",
                    str(seg.orig_start),
                    "-t",
                    str(duration),
                    "-i",
                    str(video_path),
                    "-filter:v",
                    f"setpts={setpts_factor}*PTS",
                    "-an",
                    str(part_path),
                ]
            )
            part_paths.append(part_path)

        concat_list = tmp_dir / "concat.txt"
        concat_list.write_text(
            "\n".join(f"file '{p.resolve()}'" for p in part_paths) + "\n"
        )
        _run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-c",
                "copy",
                str(out_path),
            ]
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return out_path


def jumpcut_video(
    video_path: str | Path,
    target_duration: float,
    out_path: str | Path,
    cut_interval: float = 0.6,
) -> Path:
    """Option 2 (recommended): tile short segments of the source video --
    cut every `cut_interval` seconds, looping back to the start once
    exhausted -- to fill `target_duration`. No pitch/formant concerns
    here (it's silent, audio comes from the mix in Stage 10), just visual
    jump-cuts that read as an intentional style choice rather than broken
    sync."""
    _check_ffmpeg()
    video_path = Path(video_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        capture_output=True,
        text=True,
    )
    try:
        source_duration = float(probe.stdout.strip())
    except ValueError:
        raise RuntimeError(f"Could not determine source video duration: {probe.stderr}")

    tmp_dir = out_path.parent / f".{out_path.stem}_jumpcut_parts"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    part_paths = []

    try:
        t = 0.0
        cursor = 0.0
        i = 0
        while t < target_duration:
            chunk_len = min(cut_interval, target_duration - t)
            src_start = cursor % max(source_duration - chunk_len, 0.01)
            part_path = tmp_dir / f"part_{i:04d}.mp4"
            _run(
                [
                    "ffmpeg",
                    "-y",
                    "-ss",
                    str(src_start),
                    "-i",
                    str(video_path),
                    "-t",
                    str(chunk_len),
                    "-an",
                    str(part_path),
                ]
            )
            part_paths.append(part_path)
            t += chunk_len
            cursor += chunk_len
            i += 1

        concat_list = tmp_dir / "concat.txt"
        concat_list.write_text(
            "\n".join(f"file '{p.resolve()}'" for p in part_paths) + "\n"
        )
        _run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-c",
                "copy",
                str(out_path),
            ]
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return out_path


def mux_audio_video(
    video_path: str | Path, audio_path: str | Path, out_path: str | Path
) -> Path:
    """Combine the (visual-only) stretched/jump-cut video with the final
    mixed audio."""
    _check_ffmpeg()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-i",
            str(audio_path),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-shortest",
            str(out_path),
        ]
    )
    return out_path
