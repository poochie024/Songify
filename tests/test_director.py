"""Stage 3 -- built last, per the spec. These tests cover the defensive
JSON parsing and validation only; they never call the live API (no network,
no API key needed) -- select_hook() itself is exercised only by hand
against a real key, same as the spec recommends doing for the DSP chain."""
from __future__ import annotations

import json

import pytest

from songify.director import (
    parse_director_response,
    validate_hook_selection,
    manual_hook_selection,
)
from songify.config import HookSelection, WordNote

VALID_PAYLOAD = {
    "start": 12.0,
    "end": 22.0,
    "hook_phrase": "circumstantial evidence",
    "key": "D",
    "scale": "minor",
    "mood": "ominous",
    "bpm": 92,
    "word_notes": [
        {"word": "circumstantial", "start": 12.2, "end": 13.0, "scale_degree": 0},
        {"word": "evidence", "start": 13.0, "end": 13.6, "scale_degree": 2},
    ],
}


def test_parse_clean_json():
    hook = parse_director_response(json.dumps(VALID_PAYLOAD))
    assert hook.hook_phrase == "circumstantial evidence"
    assert hook.key == "D"
    assert len(hook.word_notes) == 2


def test_parse_strips_markdown_fences():
    fenced = "```json\n" + json.dumps(VALID_PAYLOAD) + "\n```"
    hook = parse_director_response(fenced)
    assert hook.hook_phrase == "circumstantial evidence"


def test_parse_rejects_invalid_json():
    with pytest.raises(ValueError, match="not valid JSON"):
        parse_director_response("{not json at all")


def test_validate_rejects_end_before_start():
    hook = HookSelection.from_dict({**VALID_PAYLOAD, "start": 20.0, "end": 15.0})
    with pytest.raises(ValueError, match="must be after start"):
        validate_hook_selection(hook)


def test_validate_rejects_out_of_range_duration():
    hook = HookSelection.from_dict({**VALID_PAYLOAD, "start": 0.0, "end": 1.0})
    with pytest.raises(ValueError, match="sane range"):
        validate_hook_selection(hook)


def test_validate_rejects_bad_key():
    hook = HookSelection.from_dict({**VALID_PAYLOAD, "key": "H"})
    with pytest.raises(ValueError, match="Unrecognized key"):
        validate_hook_selection(hook)


def test_validate_rejects_bad_scale():
    hook = HookSelection.from_dict({**VALID_PAYLOAD, "scale": "phrygian_dominant_blah"})
    with pytest.raises(ValueError, match="Unrecognized scale"):
        validate_hook_selection(hook)


def test_validate_rejects_word_notes_outside_hook_window():
    payload = {
        **VALID_PAYLOAD,
        "word_notes": [{"word": "evidence", "start": 100.0, "end": 101.0, "scale_degree": 0}],
    }
    hook = HookSelection.from_dict(payload)
    with pytest.raises(ValueError, match="outside the hook window"):
        validate_hook_selection(hook)


def test_validate_rejects_hook_past_total_duration():
    hook = HookSelection.from_dict(VALID_PAYLOAD)
    with pytest.raises(ValueError, match="past the transcript"):
        validate_hook_selection(hook, total_duration=15.0)


def test_manual_hook_selection_roundtrip(tmp_path):
    path = tmp_path / "hook.json"
    path.write_text(json.dumps(VALID_PAYLOAD))
    hook = manual_hook_selection(str(path))
    assert hook.key == "D"
    assert hook.scale == "minor"
