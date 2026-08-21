# Songify

Autotuned news. An automated Auto-Tune the News-style pipeline: give it a
URL to a news/TV clip, get back a short-form video where the speech has
been retuned into a melody over a beat.

Full design doc: `songify-pipeline-spec.pdf`. Setup instructions:
[`SETUP.md`](SETUP.md).

## Pipeline stages

| # | Stage | Module |
|---|-------|--------|
| 1 | Ingest (yt-dlp + ffmpeg) | `songify/ingest.py` |
| 2 | Transcribe (faster-whisper, word timestamps) | `songify/transcribe.py` |
| 3 | Hook selection (LLM director) | `songify/director.py` |
| 4 | Segment + isolate | `songify/isolate.py` |
| 5 | Pitch analysis (pyworld) | `songify/pitch.py` |
| 6 | Melody assignment | `songify/melody.py` |
| 7 | Resynthesis (pyworld) | `songify/resynth.py` |
| 8 | Rhythm / quantization | `songify/rhythm.py` |
| 9 | Backing track | `songify/backing.py` |
| 10 | Mix | `songify/mix.py` |
| 11 | Video remux | `songify/video.py` |
| 12 | Delivery (crop + captions) | `songify/delivery.py` |

`songify/pipeline.py` orchestrates them behind a CLI, and `songify/scales.py`
holds the shared music-theory helpers (MIDI/Hz conversion, scale snapping).

## Quick start

```bash
# See SETUP.md for the full (order-matters) install.
source .venv/bin/activate

# 1. Prove the vocoder round trip first (Stages 1/2/5/7, unchanged).
python -m songify.pipeline roundtrip --wav path/to/audio.wav --workdir ./work

# 2. Ship a listenable artifact: hard autotune, snap-to-scale (Stage 6).
python -m songify.pipeline melody --wav path/to/audio.wav --workdir ./work \
    --key D --scale minor

# 3. Sounds like a song: + rhythm quantization, backing track, mix
#    (Stages 8/9/10). Needs word timings -- pass --words-json or let it
#    run faster-whisper.
python -m songify.pipeline song --wav path/to/audio.wav --words-json words.json \
    --workdir ./work --key D --scale minor --bpm 100

# 4. Full pipeline, URL to delivered 9:16 clip with burned-in captions.
#    Use --manual-hook while developing (see songify/director.py) to avoid
#    depending on the LLM call/API key.
python -m songify.pipeline full --url "<clip url>" --workdir ./work \
    --manual-hook hook.json
```

Run `python -m songify.pipeline <subcommand> --help` for the full flag
list. The subcommands mirror the spec's build order, not the stage
numbering -- see the docstring in `songify/pipeline.py`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

56 tests, fully offline, against synthesized audio/video fixtures (no real
broadcast clips downloaded or committed -- see `tests/conftest.py` and
[SETUP.md](SETUP.md) for why).

## Loop library (Stage 9)

Backing loops aren't shipped in this repo -- see
[`loops/README.md`](loops/README.md) for the manifest schema to drop your
own royalty-free loops into.

## A note on distribution

The DSP is the easy part. Source clips are network-owned, and even
well-established fair-use/parody commentary in this exact format has
historically drawn routine takedowns. Test platform response with
throwaway uploads before investing further -- see SETUP.md's last section.
