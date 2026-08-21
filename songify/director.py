"""Stage 3 -- Hook selection (LLM director). Built LAST, per the spec.

This is the only stage where the LLM does creative work; everything else
in the pipeline is deterministic DSP. During Stages 1/2/5/6/7/8/9
development, skip this module entirely and hand-write a HookSelection JSON
file instead (see `manual_hook_selection` / the `--manual-hook` pipeline
flag) -- debugging taste and DSP at the same time is how this kind of
project stalls.

We ask Claude for strict JSON via `output_config.format` (a json_schema
constraint), which guarantees the first text block parses -- but we still
parse defensively (strip stray markdown fences, validate ranges) because
"guaranteed valid JSON" is not the same as "guaranteed sane hook
selection," and a bad key/scale/timestamp here corrupts every stage
downstream.
"""
from __future__ import annotations

import json
import os
from typing import Optional

from .config import HookSelection, Word, WordNote
from .scales import normalize_key, normalize_scale, SCALES

DEFAULT_MODEL = os.environ.get("SONGIFY_DIRECTOR_MODEL", "claude-opus-5")

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "start": {"type": "number"},
        "end": {"type": "number"},
        "hook_phrase": {"type": "string"},
        "key": {"type": "string"},
        "scale": {"type": "string", "enum": sorted(SCALES.keys())},
        "mood": {"type": "string"},
        "bpm": {"type": "number"},
        "word_notes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "word": {"type": "string"},
                    "start": {"type": "number"},
                    "end": {"type": "number"},
                    "scale_degree": {"type": "integer"},
                },
                "required": ["word", "start", "end", "scale_degree"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["start", "end", "hook_phrase", "key", "scale", "mood", "word_notes"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """\
You are the creative director for an "Auto-Tune the News" style remix \
pipeline. You are given a word-level transcript (word, start, end \
seconds) of a short news/interview clip.

Pick the single best 8-15 second "money segment" -- the part that is \
funniest or most quotable on its own, ideally with one short repeatable \
phrase (the "hook"). Propose a musical key (a root note name like "D" or \
"F#") and scale/mood that fits the emotional tone of the line (e.g. a \
minor key for something ominous, a major key for something absurdly \
triumphant). Then assign a scale degree (a small integer, 0-based index \
into that scale, may go negative or beyond the scale length to reach \
other octaves) to each word inside the hook phrase only -- this becomes \
its imposed melody.

Respond with ONLY the JSON object described by the schema. No prose, no \
markdown code fences, no commentary before or after.
"""


def _format_transcript(words: list[Word]) -> str:
    return "\n".join(f"{w.start:.2f}\t{w.end:.2f}\t{w.word}" for w in words)


def _strip_code_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        t = "\n".join(lines)
    return t.strip()


def parse_director_response(raw_text: str) -> HookSelection:
    """Defensive parse: strip fences if present, load JSON, validate."""
    cleaned = _strip_code_fences(raw_text)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Director response was not valid JSON after fence-stripping: {e}\n"
            f"Raw response:\n{raw_text[:2000]}"
        ) from e

    hook = HookSelection.from_dict(data)
    validate_hook_selection(hook)
    return hook


def validate_hook_selection(hook: HookSelection, total_duration: Optional[float] = None) -> None:
    """Raise ValueError with a clear message on anything downstream stages
    can't safely consume -- better to fail loudly here than produce a
    corrupted mix three stages later."""
    if hook.end <= hook.start:
        raise ValueError(f"Hook end ({hook.end}) must be after start ({hook.start})")

    duration = hook.end - hook.start
    if not (3.0 <= duration <= 30.0):
        raise ValueError(
            f"Hook duration {duration:.1f}s is outside a sane range (3-30s); "
            "the spec asks for an 8-15s money segment."
        )

    if total_duration is not None and hook.end > total_duration + 0.5:
        raise ValueError(
            f"Hook end ({hook.end}) is past the transcript's end ({total_duration})"
        )

    # Raises ValueError itself on bad key/scale names.
    normalize_key(hook.key)
    normalize_scale(hook.scale)

    if not hook.hook_phrase.strip():
        raise ValueError("hook_phrase is empty")

    for note in hook.word_notes:
        if note.end <= note.start:
            raise ValueError(f"word_notes entry {note.word!r} has end <= start")
        if note.start < hook.start - 0.5 or note.end > hook.end + 0.5:
            raise ValueError(
                f"word_notes entry {note.word!r} ({note.start}-{note.end}) falls "
                f"outside the hook window ({hook.start}-{hook.end})"
            )


def select_hook(
    words: list[Word],
    model: str = DEFAULT_MODEL,
    max_retries: int = 1,
) -> HookSelection:
    """Call Claude to pick the hook segment and melody. Requires the
    `anthropic` package and ANTHROPIC_API_KEY (or another credential source
    the SDK resolves automatically -- see the claude-api skill)."""
    import anthropic

    client = anthropic.Anthropic()
    transcript = _format_transcript(words)
    total_duration = words[-1].end if words else None

    last_error: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        response = client.messages.create(
            model=model,
            max_tokens=4096,
            system=SYSTEM_PROMPT,
            output_config={"format": {"type": "json_schema", "schema": RESPONSE_SCHEMA}},
            messages=[{"role": "user", "content": f"Transcript:\n{transcript}"}],
        )
        text = next((b.text for b in response.content if b.type == "text"), "")
        try:
            hook = parse_director_response(text)
            validate_hook_selection(hook, total_duration=total_duration)
            return hook
        except ValueError as e:
            last_error = e
            continue

    raise RuntimeError(
        f"Director failed to produce a valid hook selection after "
        f"{max_retries + 1} attempt(s): {last_error}"
    )


def manual_hook_selection(path: str) -> HookSelection:
    """Load a hand-written HookSelection JSON instead of calling the LLM.
    This is the recommended path while Stages 1/2/5-9 are still being
    debugged -- see the module docstring."""
    hook = HookSelection.load(path)
    validate_hook_selection(hook)
    return hook
