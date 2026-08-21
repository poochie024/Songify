"""Stage 2 -- Transcribe with word timestamps.

faster-whisper gives us word-level boundaries, which is the scaffolding
every downstream stage reads: hook selection (Stage 3), melody assignment
(Stage 6), and rhythm quantization (Stage 8) all index off word timing.

Speaker diarization (pyannote.audio) is optional and imported lazily -- it
is not in the core dependency set (it drags in its own heavy stack) and a
missing install must not break plain transcription.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from .config import Word, words_to_json


def transcribe(
    wav_path: str | Path,
    model_size: str = "small",
    device: str = "cpu",
    compute_type: str = "int8",
    language: Optional[str] = None,
) -> list[Word]:
    """Run faster-whisper with word_timestamps=True and flatten to a list
    of Word (one per transcribed word, in chronological order)."""
    from faster_whisper import WhisperModel

    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    segments, _info = model.transcribe(
        str(wav_path),
        word_timestamps=True,
        language=language,
    )

    words: list[Word] = []
    for seg in segments:
        if not seg.words:
            continue
        for w in seg.words:
            words.append(
                Word(
                    word=w.word.strip(),
                    start=float(w.start),
                    end=float(w.end),
                    prob=float(getattr(w, "probability", 0.0) or 0.0),
                )
            )
    return words


def diarize(wav_path: str | Path, hf_token: Optional[str] = None) -> list[tuple[float, float, str]]:
    """Optional: pyannote.audio speaker diarization. Returns a list of
    (start, end, speaker_label) turns. Requires `pip install pyannote.audio`
    and a HuggingFace token with access to the pretrained pipeline -- neither
    is a core dependency, so this is only called when the caller opts in.
    """
    try:
        from pyannote.audio import Pipeline
    except ImportError as e:
        raise ImportError(
            "pyannote.audio is not installed. Diarization is optional for v1 "
            "-- install with `pip install pyannote.audio` if you want per-"
            "speaker melodic registers."
        ) from e

    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1", use_auth_token=hf_token
    )
    diarization = pipeline(str(wav_path))
    turns: list[tuple[float, float, str]] = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        turns.append((turn.start, turn.end, speaker))
    return turns


def assign_speakers(words: list[Word], turns: list[tuple[float, float, str]]) -> list[Word]:
    """Label each word with the diarization turn its midpoint falls in."""
    out = []
    for w in words:
        mid = (w.start + w.end) / 2.0
        speaker = None
        for start, end, label in turns:
            if start <= mid <= end:
                speaker = label
                break
        out.append(Word(word=w.word, start=w.start, end=w.end, speaker=speaker, prob=w.prob))
    return out


def transcribe_to_json(
    wav_path: str | Path,
    out_json: str | Path,
    model_size: str = "small",
    diarize_audio: bool = False,
    hf_token: Optional[str] = None,
) -> list[Word]:
    words = transcribe(wav_path, model_size=model_size)
    if diarize_audio:
        turns = diarize(wav_path, hf_token=hf_token)
        words = assign_speakers(words, turns)
    words_to_json(words, str(out_json))
    return words
