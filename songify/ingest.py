"""Stage 1 -- Ingest.

Pull the source clip with yt-dlp, keep the original video (needed for the
Stage 11 remux), and extract a mono 44.1kHz wav for the DSP chain.

Mono matters: pyworld's F0 estimation wants a single voice signal. Feed it
a stereo-downmix-gone-wrong or two discrete channels and you get two
independent, disagreeing F0 estimates.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

DEFAULT_SR = 44100


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )


def check_tools() -> None:
    """Fail fast with a clear message rather than a confusing subprocess
    traceback if ffmpeg/yt-dlp aren't on PATH."""
    missing = [t for t in ("ffmpeg", "yt-dlp") if shutil.which(t) is None]
    if missing:
        raise EnvironmentError(
            f"Missing required system tool(s): {', '.join(missing)}. "
            "Install ffmpeg via your OS package manager; yt-dlp via pip "
            "(it's also usable as a Python module, see download_source)."
        )


def download_source(url: str, outdir: str | Path, filename: str = "source") -> Path:
    """Download best video+audio, muxed to mp4. Returns the video path."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    video_path = outdir / f"{filename}.mp4"
    _run(
        [
            "yt-dlp",
            "-f",
            "bestvideo+bestaudio",
            "--merge-output-format",
            "mp4",
            url,
            "-o",
            str(video_path),
        ]
    )
    if not video_path.exists():
        raise RuntimeError(f"yt-dlp reported success but {video_path} is missing")
    return video_path


def extract_audio(
    video_path: str | Path, wav_path: str | Path, sr: int = DEFAULT_SR
) -> Path:
    """ffmpeg -i source.mp4 -vn -ar 44100 -ac 1 source.wav"""
    video_path = Path(video_path)
    wav_path = Path(wav_path)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    _run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-ar",
            str(sr),
            "-ac",
            "1",
            str(wav_path),
        ]
    )
    return wav_path


def ingest(url: str, outdir: str | Path) -> tuple[Path, Path]:
    """Full Stage 1: download, extract mono wav. Returns (video_path, wav_path)."""
    check_tools()
    outdir = Path(outdir)
    video_path = download_source(url, outdir)
    wav_path = extract_audio(video_path, outdir / "source.wav")
    return video_path, wav_path
