# Setup

Verified on Ubuntu 24.04 / Python 3.11 while building this repo. Same
order as the spec, because the order is the part that actually matters --
two of these packages fail in misleading ways if you install them out of
sequence.

## Step 1 -- system packages

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg rubberband-cli librubberband-dev
```

(macOS: `brew install ffmpeg rubberband`. Windows: `winget install ffmpeg`
and grab a Rubber Band CLI build, or use WSL.)

These are OS-level, not pip. `pyrubberband` shells out to the `rubberband`
CLI at runtime; several pip packages check for `ffmpeg` at import/runtime
too. Installing them first avoids confusing failures later that look like
Python problems but aren't.

## Step 2 -- build toolchain

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install numpy scipy cython
```

`pyworld` (Stage 5/7) compiles from C source and needs a working compiler
(`gcc`/`clang`) plus Cython *already installed* before pip reaches it. On a
machine without build tools, or with cython missing, it fails with an error
that looks unrelated to the real cause.

## Step 3 -- core pipeline

```bash
pip install pyworld
pip install -r requirements.txt
```

Installed and import-tested cleanly in this environment: `numpy` 2.4.6,
`scipy` 1.17.1, `Cython` 3.2.9, `pyworld` 0.3.5, `yt-dlp`, `faster-whisper`
1.2.1, `pyrubberband` 0.4.0, `pydub` 0.25.1, `soundfile` 0.14.0,
`pyloudnorm` 0.2.0, `anthropic` 1.0.0. No dependency conflicts, no manual
backtracking needed.

## Step 4 -- optional, deferred

```bash
# Only if a clip actually has a music bed / heavy room tone, or you want
# per-speaker diarization -- do this in its OWN virtualenv:
pip install -r requirements-optional.txt
```

`demucs` (Stage 4 source separation) and `pyannote.audio` (Stage 2
diarization) both pull in PyTorch -- multiple gigabytes, and the most
common source of unresolvable version-conflict loops in this stack. Clean
broadcast audio doesn't need either. `songify.isolate.isolate_vocals` and
`songify.transcribe.diarize` both raise a clear, actionable error if these
aren't installed rather than failing at import time for pipeline runs that
never touch them.

## Dev / test extras

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

56 tests, all passing as of this build. They run entirely offline against
synthesized audio/video fixtures (see `tests/conftest.py` and the module
docstrings in `tests/`) -- no real broadcast clips are downloaded or
committed, for the same fair-use/distribution reasons the spec calls out.

## Network dependencies at RUN time (not build time)

Two things need network access the *first* time they run, separate from
anything above:

- **`faster-whisper` (Stage 2)** downloads model weights from
  `huggingface.co` on first use, then caches them locally.
- **`songify.director` (Stage 3)** calls the Anthropic API and needs
  `ANTHROPIC_API_KEY` set (or another credential source the `anthropic`
  SDK resolves automatically).

If your network policy blocks `huggingface.co` (some sandboxed/CI
environments do -- this repo was built in one), either allowlist it once
to warm the cache, or point `faster-whisper`'s `model_size` argument at a
local CTranslate2 model directory you've fetched separately. Everything
else in the pipeline runs fully offline.

## Distribution constraint (read this before uploading anything)

Per the spec: source clips are network-owned. Fair-use/parody commentary
is the legal grounding this format has always operated under, and even
under it, takedowns are routine. The DSP is the easy part -- budget your
time accordingly, and test platform response with throwaway uploads
before investing further.
