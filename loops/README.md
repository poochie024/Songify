# Loop library

Stage 9 (`songify/backing.py`) selects backing loops from a flat manifest
rather than generating music. Drop royalty-free loop files in here (or
point `--loops-dir` at wherever you keep them) and describe them in
`manifest.json`:

```json
[
  { "path": "drums_dm_90.wav", "key": "D", "bpm": 90, "type": "drums" },
  { "path": "bass_dm_90.wav",  "key": "D", "bpm": 90, "type": "bass" },
  { "path": "pad_dm_90.wav",   "key": "D", "bpm": 90, "type": "pad" }
]
```

- `path` is relative to the manifest file's own directory.
- `key` is a root note name (`C`, `D`, `F#`, `Bb`, ...) -- the loop's tonal
  center, not a full chord/scale (pads should be scale-ambiguous enough
  that a +/-3 semitone transpose still sits in key).
- `type` is one of `drums`, `bass`, `pad`. Add more loops of the same type
  at different keys/BPMs to widen the selection pool -- `select_loop`
  always prefers the closest match over stretching one loop to cover
  everything.
- `bpm` is the loop's native tempo; `select_loop`/`build_backing_track`
  time-stretch it to the track's target BPM with Rubber Band, so it
  doesn't need to be exact, just close (large stretches to reach a very
  different BPM are the "sounds like a wobbling puddle" failure mode --
  keep the library's BPM spread reasonably dense).

No loops are committed to this repo (it's source code, not an audio
asset store, and "royalty-free" needs to be verified per-file by whoever
sources them) -- `manifest.json` here is intentionally absent until you
add real files. `songify.backing` degrades gracefully with an empty/
missing manifest (silence in place of that layer) so the rest of the
pipeline still runs without a loop library during development.
