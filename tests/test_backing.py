"""Build-order step 3 (part 2): Stage 9 -- backing track selection and
layering. Uses tiny synthetic loop files (tone bursts standing in for
drums/bass/pad) rather than real royalty-free audio -- see loops/README.md
for why no audio is committed to the repo."""
from __future__ import annotations

import json

import numpy as np
import pytest
import soundfile as sf

from songify.backing import (
    LoopInfo,
    load_manifest,
    select_loop,
    load_and_prepare_loop,
    build_backing_track,
)


def _make_loop_file(path, freq, bpm, seconds=2.0, fs=44100):
    t = np.arange(int(seconds * fs)) / fs
    x = 0.3 * np.sin(2 * np.pi * freq * t)
    sf.write(str(path), x, fs)


@pytest.fixture()
def loop_library(tmp_path):
    specs = [
        ("drums_c_100.wav", "C", 100, "drums", 220),
        ("bass_c_100.wav", "C", 100, "bass", 65),
        ("pad_c_100.wav", "C", 100, "pad", 130),
        ("drums_g_120.wav", "G", 120, "drums", 220),
    ]
    loops = []
    for fname, key, bpm, ltype, freq in specs:
        p = tmp_path / fname
        _make_loop_file(p, freq, bpm)
        loops.append(LoopInfo(path=str(p), key=key, bpm=bpm, type=ltype))

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            [
                {"path": fname, "key": key, "bpm": bpm, "type": ltype}
                for fname, key, bpm, ltype, _ in specs
            ]
        )
    )
    return tmp_path, manifest_path, loops


def test_load_manifest_resolves_entries(loop_library):
    _, manifest_path, _ = loop_library
    loaded = load_manifest(manifest_path)
    assert len(loaded) == 4
    assert {l.type for l in loaded} == {"drums", "bass", "pad"}


def test_select_loop_prefers_exact_key_and_bpm(loop_library):
    _, _, loops = loop_library
    loop, shift = select_loop(loops, "drums", key="C", bpm=100)
    assert loop.key == "C"
    assert loop.bpm == 100
    assert shift == 0


def test_select_loop_transposes_within_three_semitones(loop_library):
    _, _, loops = loop_library
    # Only a "C" drums loop and a "G" drums loop exist. G is 7 semitones
    # from C (or 5 the other way) -- outside the +/-3 semitone budget --
    # so requesting "D" (2 semitones from C, 5 from G) should pick C+2,
    # not stretch the G loop.
    loop, shift = select_loop(loops, "drums", key="D", bpm=100)
    assert loop.key == "C"
    assert shift == 2


def test_select_loop_returns_none_when_type_missing(loop_library):
    _, _, loops = loop_library
    loop, shift = select_loop(loops, "melody", key="C", bpm=100)
    assert loop is None


def test_load_and_prepare_loop_matches_target_duration(loop_library):
    _, _, loops = loop_library
    bass = next(l for l in loops if l.type == "bass")
    audio, fs = load_and_prepare_loop(bass, semitone_shift=0, target_bpm=100, target_duration=5.0)
    assert abs(len(audio) / fs - 5.0) < 0.05
    assert np.all(np.isfinite(audio))


def test_load_and_prepare_loop_stretches_for_new_bpm(loop_library):
    _, _, loops = loop_library
    drums = next(l for l in loops if l.type == "drums" and l.key == "C")
    audio, fs = load_and_prepare_loop(drums, semitone_shift=0, target_bpm=140, target_duration=3.0)
    assert abs(len(audio) / fs - 3.0) < 0.05


def test_build_backing_track_layers_bass_only_on_hook(loop_library):
    _, manifest_path, _ = loop_library
    loops = load_manifest(manifest_path)
    mix, fs = build_backing_track(
        loops, key="C", bpm=100, total_duration=4.0, hook_start=2.0, hook_end=3.0
    )
    assert np.all(np.isfinite(mix))
    assert np.max(np.abs(mix)) <= 1.0 + 1e-6

    # Energy should be higher during the hook window (bass layer active)
    # than in an equal-length window with no hook, all else equal.
    hook_slice = mix[int(2.0 * fs) : int(3.0 * fs)]
    non_hook_slice = mix[int(0.0 * fs) : int(1.0 * fs)]
    assert np.sqrt(np.mean(hook_slice**2)) > np.sqrt(np.mean(non_hook_slice**2))


def test_build_backing_track_handles_empty_manifest():
    mix, fs = build_backing_track([], key="C", bpm=100, total_duration=2.0, hook_start=0.5, hook_end=1.0)
    assert len(mix) == int(2.0 * fs)
    assert np.all(mix == 0.0)
