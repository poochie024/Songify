"""Stage 12 -- delivery: caption grouping/formatting (pure logic, no ffmpeg)."""
from __future__ import annotations

from songify.config import Word
from songify.delivery import build_srt, _srt_timestamp


def test_srt_timestamp_format():
    assert _srt_timestamp(0.0) == "00:00:00,000"
    assert _srt_timestamp(65.25) == "00:01:05,250"


def test_build_srt_groups_words_by_gap():
    words = [
        Word(word="the", start=0.0, end=0.2),
        Word(word="circumstantial", start=0.25, end=0.9),
        Word(word="evidence", start=0.95, end=1.4),
        # big gap here
        Word(word="wow", start=3.0, end=3.3),
    ]
    srt = build_srt(words)
    cards = srt.strip().split("\n\n")
    assert len(cards) == 2
    assert "circumstantial evidence" in cards[0]
    assert "wow" in cards[1]


def test_build_srt_uppercases_hook_phrase_card():
    words = [
        Word(word="circumstantial", start=0.0, end=0.6),
        Word(word="evidence", start=0.65, end=1.2),
    ]
    srt = build_srt(words, hook_phrase="circumstantial evidence")
    assert "CIRCUMSTANTIAL EVIDENCE" in srt


def test_build_srt_empty_words():
    assert build_srt([]) == ""
