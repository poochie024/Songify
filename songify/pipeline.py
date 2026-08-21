"""Orchestrator / CLI.

Subcommands mirror the spec's build order rather than the stage numbering,
so the pipeline can be exercised incrementally the way it was built:

  roundtrip   Stages 1(local)/2/5/7 -- prove the vocoder round trip is
              bit-similar before anything else is trusted.
  melody      + Stage 6 (snap-to-scale) -- ship a listenable artifact.
  song        + Stages 8/9/10 -- rhythm, backing track, mix. Sounds like a
              song instead of a pitched voice.
  full        + Stages 3/4/11/12 -- hook selection (LLM or --manual-hook),
              segment isolation, video remux, 9:16 + captions. The whole
              pipeline, url to delivered clip.

Every subcommand accepts either `--url` (runs Stage 1 for you) or
`--wav`/`--video` (use already-downloaded/local media, useful for
iterating on DSP without re-downloading).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import ingest, transcribe as transcribe_mod, pitch, melody, resynth, rhythm, backing, mix, isolate, video as video_mod, delivery, director
from .config import Word, words_from_json, words_to_json, HookSelection


def _get_audio(args, workdir: Path) -> Path:
    if args.wav:
        return Path(args.wav)
    if args.url:
        _, wav_path = ingest.ingest(args.url, workdir)
        return wav_path
    raise SystemExit("Provide --wav or --url")


def _get_words(args, wav_path: Path, workdir: Path) -> list[Word]:
    if args.words_json:
        return words_from_json(args.words_json)
    words = transcribe_mod.transcribe(wav_path, model_size=args.whisper_model)
    words_to_json(words, str(workdir / "words.json"))
    return words


def cmd_roundtrip(args):
    """Build-order step 1: analyze then resynthesize UNCHANGED."""
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    wav_path = _get_audio(args, workdir)
    x, fs = pitch.load_wav_mono_f64(wav_path)
    feat = pitch.analyze(x, fs, frame_period=args.frame_period)
    y = resynth.synthesize(feat.f0, feat.sp, feat.ap, fs, frame_period=args.frame_period)

    out_path = resynth.save_wav(y, fs, workdir / "roundtrip.wav")
    print(f"Wrote {out_path} ({len(y)/fs:.2f}s, input was {len(x)/fs:.2f}s)")

    # Stage 2 is only exercised here if the caller opts in with
    # --words-json (pre-transcribed) or --transcribe (run faster-whisper
    # now). It's not automatic just because a wav is present: faster-
    # whisper downloads model weights from Hugging Face on first use, and
    # a roundtrip check should work offline once you already have audio.
    if args.words_json:
        words = _get_words(args, wav_path, workdir)
        print(f"Loaded {len(words)} transcribed words")
    elif getattr(args, "transcribe", False):
        words = _get_words(args, wav_path, workdir)
        print(f"Transcribed {len(words)} words")


def cmd_melody(args):
    """Build-order step 2: + Stage 6, snap-to-scale."""
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    wav_path = _get_audio(args, workdir)
    x, fs = pitch.load_wav_mono_f64(wav_path)
    feat = pitch.analyze(x, fs, frame_period=args.frame_period)

    snapped = melody.snap_to_scale(feat.f0, key=args.key, scale=args.scale)
    smoothed = melody.apply_portamento(snapped, args.frame_period, ramp_ms=args.portamento_ms)

    y = resynth.synthesize(smoothed, feat.sp, feat.ap, fs, frame_period=args.frame_period)
    out_path = resynth.save_wav(y, fs, workdir / "melody.wav")
    print(f"Wrote {out_path} (key={args.key} scale={args.scale})")


def cmd_song(args):
    """Build-order step 3: + Stages 8/9/10 -- rhythm, backing, mix."""
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    wav_path = _get_audio(args, workdir)
    words = _get_words(args, wav_path, workdir)

    x, fs = pitch.load_wav_mono_f64(wav_path)
    feat = pitch.analyze(x, fs, frame_period=args.frame_period)

    snapped = melody.snap_to_scale(feat.f0, key=args.key, scale=args.scale)
    smoothed = melody.apply_portamento(snapped, args.frame_period, ramp_ms=args.portamento_ms)
    vocal = resynth.synthesize(smoothed, feat.sp, feat.ap, fs, frame_period=args.frame_period)

    plan = rhythm.compute_quantization_plan(words, bpm=args.bpm, clip_duration=len(vocal) / fs)
    vocal_quantized = rhythm.render_quantized_audio(vocal, fs, plan)

    total_duration = len(vocal_quantized) / fs
    loops = backing.load_manifest(args.loops_manifest) if args.loops_manifest else []
    beat, beat_fs = backing.build_backing_track(
        loops, key=args.key, bpm=args.bpm, total_duration=total_duration,
        hook_start=args.hook_start or 0.0, hook_end=args.hook_end or total_duration,
        fs_out=fs,
    )

    hook_regions = [(args.hook_start, args.hook_end)] if args.hook_start is not None else []
    mixed = mix.mix_tracks(vocal_quantized, beat, fs, hook_regions=hook_regions)

    out_path = resynth.save_wav(mixed, fs, workdir / "song.wav")
    print(f"Wrote {out_path} ({total_duration:.2f}s, bpm={args.bpm})")


def cmd_full(args):
    """Full pipeline: Stage 3 (LLM or manual hook) through Stage 12."""
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    if args.url:
        video_path, wav_path = ingest.ingest(args.url, workdir)
    else:
        video_path = Path(args.video)
        wav_path = Path(args.wav)

    words = _get_words(args, wav_path, workdir)

    if args.manual_hook:
        hook = director.manual_hook_selection(args.manual_hook)
    else:
        hook = director.select_hook(words)
    hook.save(str(workdir / "hook.json"))
    print(f"Hook: {hook.hook_phrase!r} [{hook.start:.1f}-{hook.end:.1f}s] {hook.key} {hook.scale}")

    seg_wav = isolate.cut_segment(wav_path, hook.start, hook.end, workdir / "segment.wav")
    seg_video = isolate.cut_video_segment(video_path, hook.start, hook.end, workdir / "segment.mp4")

    if isolate.needs_isolation(seg_wav):
        print("Segment looks like it may need vocal isolation (demucs) -- "
              "install demucs separately and re-run isolate.isolate_vocals if needed.")

    seg_words = [
        Word(word=w.word, start=w.start - hook.start, end=w.end - hook.start, speaker=w.speaker)
        for w in words if hook.start <= w.start < hook.end
    ]

    x, fs = pitch.load_wav_mono_f64(seg_wav)
    feat = pitch.analyze(x, fs, frame_period=args.frame_period)

    snapped = melody.snap_to_scale(feat.f0, key=hook.key, scale=hook.scale)
    if hook.word_notes:
        snapped = melody.impose_melody(
            snapped, feat.t,
            [n for n in hook.word_notes],
            key=hook.key, scale=hook.scale,
        )
    smoothed = melody.apply_portamento(snapped, args.frame_period, ramp_ms=args.portamento_ms)
    vocal = resynth.synthesize(smoothed, feat.sp, feat.ap, fs, frame_period=args.frame_period)

    bpm = args.bpm or hook.bpm or 100.0
    plan = rhythm.compute_quantization_plan(seg_words, bpm=bpm, clip_duration=len(vocal) / fs)
    vocal_quantized = rhythm.render_quantized_audio(vocal, fs, plan)
    total_duration = len(vocal_quantized) / fs

    loops = backing.load_manifest(args.loops_manifest) if args.loops_manifest else []
    beat, _ = backing.build_backing_track(
        loops, key=hook.key, bpm=bpm, total_duration=total_duration,
        hook_start=0.0, hook_end=total_duration, fs_out=fs,
    )
    mixed = mix.mix_tracks(vocal_quantized, beat, fs, hook_regions=[(0.0, total_duration)])
    mix_path = resynth.save_wav(mixed, fs, workdir / "final_mix.wav")

    jumpcut_path = video_mod.jumpcut_video(seg_video, total_duration, workdir / "jumpcut.mp4")
    muxed_path = video_mod.mux_audio_video(jumpcut_path, mix_path, workdir / "muxed.mp4")

    final_path = delivery.deliver(
        muxed_path, seg_words, hook.hook_phrase, workdir / "final.mp4", workdir / "delivery_tmp"
    )
    print(f"Wrote {final_path}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="songify", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp):
        sp.add_argument("--url", help="Source clip URL (runs Stage 1)")
        sp.add_argument("--wav", help="Already-extracted mono wav (skip Stage 1)")
        sp.add_argument("--words-json", help="Pre-transcribed Stage 2 output")
        sp.add_argument("--whisper-model", default="small")
        sp.add_argument("--workdir", default="./songify_work")
        sp.add_argument("--frame-period", type=float, default=5.0)

    rt = sub.add_parser("roundtrip", help="Stages 1/2/5/7 unchanged")
    common(rt)
    rt.add_argument(
        "--transcribe", action="store_true",
        help="Also run Stage 2 (faster-whisper) -- downloads model weights on first use",
    )
    rt.set_defaults(func=cmd_roundtrip)

    mel = sub.add_parser("melody", help="+ Stage 6 snap-to-scale")
    common(mel)
    mel.add_argument("--key", default="C")
    mel.add_argument("--scale", default="major")
    mel.add_argument("--portamento-ms", type=float, default=40.0)
    mel.set_defaults(func=cmd_melody)

    song = sub.add_parser("song", help="+ Stages 8/9/10 rhythm/backing/mix")
    common(song)
    song.add_argument("--key", default="C")
    song.add_argument("--scale", default="major")
    song.add_argument("--portamento-ms", type=float, default=40.0)
    song.add_argument("--bpm", type=float, default=100.0)
    song.add_argument("--loops-manifest")
    song.add_argument("--hook-start", type=float)
    song.add_argument("--hook-end", type=float)
    song.set_defaults(func=cmd_song)

    full = sub.add_parser("full", help="Full pipeline, Stages 1-12")
    full.add_argument("--url")
    full.add_argument("--video")
    full.add_argument("--wav")
    full.add_argument("--words-json")
    full.add_argument("--whisper-model", default="small")
    full.add_argument("--workdir", default="./songify_work")
    full.add_argument("--frame-period", type=float, default=5.0)
    full.add_argument("--portamento-ms", type=float, default=40.0)
    full.add_argument("--bpm", type=float)
    full.add_argument("--loops-manifest")
    full.add_argument("--manual-hook", help="Path to a hand-written HookSelection JSON (skip the LLM call)")
    full.set_defaults(func=cmd_full)

    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
