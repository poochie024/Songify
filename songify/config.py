"""Shared data structures passed between pipeline stages.

Kept dependency-free (stdlib only) so every stage module can import this
without pulling in numpy/pyworld/etc just to move data around.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional
import json


@dataclass
class Word:
    """A single transcribed word with timing (Stage 2 output)."""

    word: str
    start: float  # seconds
    end: float  # seconds
    speaker: Optional[str] = None
    prob: Optional[float] = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Word":
        return cls(
            word=d["word"],
            start=float(d["start"]),
            end=float(d["end"]),
            speaker=d.get("speaker"),
            prob=d.get("prob"),
        )


@dataclass
class WordNote:
    """A per-word target scale degree, as assigned by the Stage 3 director
    (or by a hand-written stand-in during early development)."""

    word: str
    start: float
    end: float
    scale_degree: int  # 0-based degree index into the chosen scale

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "WordNote":
        return cls(
            word=d["word"],
            start=float(d["start"]),
            end=float(d["end"]),
            scale_degree=int(d["scale_degree"]),
        )


@dataclass
class HookSelection:
    """Stage 3 output: the money segment, its hook phrase, key/mood, and the
    per-word melody for the hook itself."""

    start: float
    end: float
    hook_phrase: str
    key: str  # e.g. "D" (root note name)
    scale: str  # e.g. "minor", "major", "dorian" -- see scales.py
    mood: str
    bpm: Optional[float] = None
    word_notes: list[WordNote] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "HookSelection":
        return cls(
            start=float(d["start"]),
            end=float(d["end"]),
            hook_phrase=str(d["hook_phrase"]),
            key=str(d["key"]),
            scale=str(d["scale"]),
            mood=str(d.get("mood", "")),
            bpm=(float(d["bpm"]) if d.get("bpm") is not None else None),
            word_notes=[WordNote.from_dict(w) for w in d.get("word_notes", [])],
        )

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "HookSelection":
        with open(path) as f:
            return cls.from_dict(json.load(f))


def words_to_json(words: list[Word], path: str) -> None:
    with open(path, "w") as f:
        json.dump([w.to_dict() for w in words], f, indent=2)


def words_from_json(path: str) -> list[Word]:
    with open(path) as f:
        raw = json.load(f)
    return [Word.from_dict(w) for w in raw]
