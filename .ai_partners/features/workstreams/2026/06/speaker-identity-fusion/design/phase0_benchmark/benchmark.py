#!/usr/bin/env python
"""Phase 0 voiceprint benchmark — SpeechBrain ECAPA-TDNN on this Mac.

Standalone research script for the speaker-identity-fusion feature. NOT product
code: it lives under the feature's design/ dir and writes a measurement report.

What it measures:
  1. model load time (first run downloads ~80MB from HuggingFace)
  2. per-utterance embedding latency (warmup excluded)
  3. resident memory before/after model load
  4. same-speaker vs cross-speaker cosine-similarity separation
     -> placeholder CLUSTER_THRESHOLD / VERIFY_THRESHOLD suggestions

Audio source (placeholder): macOS `say` generates several distinct synthetic
voices, multiple utterances each. Good enough to validate the pipeline and see
whether same/cross-speaker cosine distributions separate at all. Final
thresholds MUST be recalibrated on real human utterances — synthetic TTS
speakers are cleaner and more separable than real mics in a noisy hall.

Run:
    .venv/bin/python .ai_partners/.../phase0_benchmark/benchmark.py
Optional: SPEAKER_DEVICE=mps to try Apple GPU (default cpu).
"""
from __future__ import annotations

import argparse
import itertools
import os
import statistics
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np
import psutil
import torch
import torchaudio
from speechbrain.inference.speaker import EncoderClassifier

HERE = Path(__file__).resolve().parent
SAMPLES_DIR = HERE / "samples"
MODEL_DIR = HERE / "pretrained_ecapa"

DEVICE = os.environ.get("SPEAKER_DEVICE", "cpu")
ECAPA_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
TARGET_SR = 16000

# (voice, language) — language-appropriate sentences so a voice isn't reading a
# foreign script. Speaker identity should be content-independent; varying the
# sentences per speaker is exactly what we want to test.
VOICES = [
    ("Samantha", "en"),
    ("Daniel", "en"),
    ("Karen", "en"),
    ("Moira", "en"),
    ("Tingting", "zh"),
]

SENTENCES = {
    "en": [
        "Hello there, it is really nice to meet you today.",
        "I have been working on a few robotics projects this month.",
        "Could you please tell me where the nearest exit is?",
        "The weather has been surprisingly warm for this time of year.",
        "Let us grab a coffee and talk about the new design.",
    ],
    "zh": [
        "你好，今天很高兴认识你。",
        "这个月我一直在做几个机器人相关的项目。",
        "请问最近的出口在什么方向？",
        "今年这个时候天气出奇地暖和。",
        "我们去喝杯咖啡，聊聊新的设计方案吧。",
    ],
}


def log(msg: str) -> None:
    print(msg, flush=True)


def rss_mb() -> float:
    return psutil.Process().memory_info().rss / (1024 * 1024)


def generate_samples() -> list[tuple[str, int, Path]]:
    """Generate (voice, utt_index, wav_path) via macOS `say`. Idempotent."""
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    items: list[tuple[str, int, Path]] = []
    for voice, lang in VOICES:
        sentences = SENTENCES[lang]
        vdir = SAMPLES_DIR / voice
        vdir.mkdir(exist_ok=True)
        for i, text in enumerate(sentences):
            wav = vdir / f"{i:02d}.wav"
            if not wav.exists():
                # 16kHz 16-bit mono PCM wav, directly consumable by ECAPA.
                subprocess.run(
                    ["say", "-v", voice, "-o", str(wav),
                     "--data-format=LEI16@16000", text],
                    check=True,
                )
            items.append((voice, i, wav))
    return items


def load_audio(path: Path):
    """Read a 16kHz/16-bit/mono PCM wav with the stdlib (no torchaudio/torchcodec)."""
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        n_ch = w.getnchannels()
        raw = w.readframes(w.getnframes())
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_ch > 1:
        data = data.reshape(-1, n_ch).mean(axis=1)
    if sr != TARGET_SR:
        data = torchaudio.functional.resample(
            torch.from_numpy(data), sr, TARGET_SR
        ).numpy()
    return torch.from_numpy(data).unsqueeze(0)  # [1, T]


def trim_silence(wav, sr: int = TARGET_SR, frame_ms: int = 20,
                 rel: float = 0.10, floor: float = 1e-3):
    """Energy-based trim of leading/trailing silence; returns voiced span only.

    Real VAD windows include start/end silence that drags the embedding toward
    noise. This validates whether a speech gate fixes same-speaker similarity.
    """
    x = wav.squeeze(0)
    fl = int(sr * frame_ms / 1000)
    n = x.shape[0] // fl
    if n == 0:
        return wav, x.shape[0] / sr
    rms = x[: n * fl].reshape(n, fl).pow(2).mean(dim=1).sqrt()
    thr = max(floor, rel * float(rms.max()))
    voiced = (rms > thr).nonzero().flatten()
    if voiced.numel() == 0:
        return wav, 0.0
    a = int(voiced[0]) * fl
    b = (int(voiced[-1]) + 1) * fl
    span = x[a:b]
    return span.unsqueeze(0), span.shape[0] / sr


def scan_samples(samples_dir: Path) -> list[tuple[str, int, Path]]:
    """Scan <samples_dir>/<speaker>/*.wav (real recordings, no generation)."""
    items: list[tuple[str, int, Path]] = []
    for vdir in sorted(p for p in samples_dir.iterdir() if p.is_dir()):
        for i, wav in enumerate(sorted(vdir.glob("*.wav"))):
            items.append((vdir.name, i, wav))
    if not items:
        raise SystemExit(f"no .wav found under {samples_dir} (expected <speaker>/NN.wav)")
    return items


def main() -> int:
    ap = argparse.ArgumentParser(description="ECAPA-TDNN voiceprint benchmark")
    ap.add_argument("--samples", default=None,
                    help="dir (relative to script) of <speaker>/*.wav real recordings; "
                         "default = generate synthetic `say` voices")
    ap.add_argument("--report", default="REPORT.md", help="report filename under script dir")
    ap.add_argument("--trim", action="store_true",
                    help="energy-trim leading/trailing silence before embedding")
    args = ap.parse_args()

    report_path = HERE / args.report
    synthetic = args.samples is None

    log(f"== Phase 0 voiceprint benchmark ==")
    log(f"device={DEVICE}  source={ECAPA_SOURCE}  "
        f"audio={'synthetic say' if synthetic else args.samples}")

    mem_before = rss_mb()

    if synthetic:
        log("generating placeholder samples via macOS `say` ...")
        items = generate_samples()
    else:
        log(f"scanning real samples under {args.samples} ...")
        items = scan_samples(HERE / args.samples)
    n_voices = len({v for v, _, _ in items})
    log(f"  {len(items)} utterances across {n_voices} speakers")

    log("loading ECAPA-TDNN (first run downloads ~80MB) ...")
    t0 = time.perf_counter()
    try:
        classifier = EncoderClassifier.from_hparams(
            source=ECAPA_SOURCE,
            savedir=str(MODEL_DIR),
            run_opts={"device": DEVICE},
        )
    except Exception as e:  # noqa: BLE001
        log(f"FAILED to load model: {e!r}")
        log("If this is a network error, ensure HuggingFace is reachable, "
            "then re-run (the download is cached afterwards).")
        return 1
    load_s = time.perf_counter() - t0
    mem_after = rss_mb()
    log(f"  model load: {load_s:.2f}s   RSS {mem_before:.0f}MB -> {mem_after:.0f}MB "
        f"(+{mem_after - mem_before:.0f}MB)")

    # Preload audio so we time the embedding step only.
    audios = []
    for v, i, p in items:
        wav = load_audio(p)
        if args.trim:
            wav, span = trim_silence(wav)
            if span < 0.4:  # too little voiced audio -> would be `unknown` in prod
                log(f"  WARN {v}/{i:02d}: only {span:.2f}s voiced after trim")
        audios.append((v, i, wav))

    # Warmup (model lazy-inits some kernels on first forward).
    classifier.encode_batch(audios[0][2])

    embeddings: list[tuple[str, int, "torch.Tensor"]] = []
    latencies: list[float] = []
    for v, i, wav in audios:
        t = time.perf_counter()
        emb = classifier.encode_batch(wav)  # [1, 1, D]
        latencies.append((time.perf_counter() - t) * 1000.0)
        embeddings.append((v, i, emb.squeeze().detach().cpu()))

    dim = embeddings[0][2].shape[-1]
    lat_mean = statistics.mean(latencies)
    lat_med = statistics.median(latencies)
    lat_p90 = sorted(latencies)[int(len(latencies) * 0.9) - 1]
    log(f"  embedding dim = {dim}")
    log(f"  embedding latency  mean={lat_mean:.1f}ms  median={lat_med:.1f}ms  "
        f"p90={lat_p90:.1f}ms  (n={len(latencies)})")

    # Cosine similarity (embeddings L2-normalized).
    def cos(a, b):
        a = a / a.norm()
        b = b / b.norm()
        return float((a * b).sum())

    same, cross = [], []
    for (v1, i1, e1), (v2, i2, e2) in itertools.combinations(embeddings, 2):
        s = cos(e1, e2)
        (same if v1 == v2 else cross).append(s)

    def dist(name, xs):
        return (f"{name:6s} n={len(xs):3d}  min={min(xs):+.3f}  "
                f"mean={statistics.mean(xs):+.3f}  max={max(xs):+.3f}")

    log("  cosine similarity distributions:")
    log("    " + dist("same", same))
    log("    " + dist("cross", cross))

    # Threshold sweep: pick the cut maximizing (same>=t) and (cross<t) accuracy.
    candidates = sorted(set([round(x, 3) for x in same + cross]))
    best_t, best_acc = 0.5, 0.0
    for t in candidates:
        acc = (sum(s >= t for s in same) + sum(c < t for c in cross)) / (len(same) + len(cross))
        if acc > best_acc:
            best_acc, best_t = acc, t
    gap = min(same) - max(cross)
    log(f"  best separating threshold ~ {best_t:.3f}  (acc {best_acc:.0%}, "
        f"same-min minus cross-max gap = {gap:+.3f})")

    write_report(
        device=DEVICE, dim=dim, load_s=load_s,
        mem_before=mem_before, mem_after=mem_after,
        lat_mean=lat_mean, lat_med=lat_med, lat_p90=lat_p90, n=len(latencies),
        same=same, cross=cross, best_t=best_t, best_acc=best_acc, gap=gap,
        n_voices=n_voices, n_utts=len(items),
        synthetic=synthetic, report_path=report_path,
    )
    log(f"report written: {report_path}")
    return 0


def write_report(**k) -> None:
    same, cross = k["same"], k["cross"]
    synthetic = k["synthetic"]
    report_path = k["report_path"]
    # CLUSTER for diarization (same-session grouping) can be a touch looser than
    # VERIFY for matching an enrolled identity. Anchor both to the measured cut.
    cluster_t = round(k["best_t"], 2)
    verify_t = round(min(k["best_t"] + 0.10, 0.90), 2)
    if synthetic:
        source_note = (
            "> Generated by `benchmark.py`. Audio source: **macOS `say` synthetic\n"
            "> voices** (placeholder). Latency/memory are representative of this Mac;\n"
            "> the **threshold values below are NOT production-ready** — synthetic TTS\n"
            "> speakers separate far more cleanly than real mics. Recalibrate on real\n"
            "> human utterances before shipping.")
        setup_speakers = f"- Speakers: {k['n_voices']} synthetic voices, {k['n_utts']} utterances total"
        thresh_head = "## Placeholder threshold recommendations\n> Starting points only. Re-derive from real utterances.\n"
        caveats = (
            "1. Synthetic TTS speakers are unrealistically clean — real same-speaker\n"
            "   cosine will be lower and cross-speaker higher; expect the gap to shrink.\n"
            "2. No noise, no reverb, no short/clipped utterances (Acceptance #5 needs a\n"
            "   min-duration / SNR gate that returns `unknown`).\n"
            "3. Recalibrate thresholds on real recorded utterances (the \"real samples\" pass).")
    else:
        source_note = (
            "> Generated by `benchmark.py --samples`. Audio source: **real recorded\n"
            "> utterances** (Reachy Mini mic). These thresholds are calibrated on real\n"
            "> audio — closer to production than the synthetic pass.")
        setup_speakers = f"- Speakers: {k['n_voices']} real speakers, {k['n_utts']} utterances total"
        thresh_head = "## Threshold recommendations (real audio)\n"
        caveats = (
            "1. Calibrated on this room/mic — re-check if the deployment acoustic\n"
            "   environment differs substantially (noisy hall vs quiet room).\n"
            "2. Still no short/clipped/overlapping utterances — Acceptance #5 needs a\n"
            "   min-duration / SNR gate that returns `unknown`.\n"
            f"3. Sample size is small ({k['n_utts']} utts); add more speakers to tighten.")
    md = f"""# Phase 0 — Voiceprint Model Benchmark (ECAPA-TDNN)

{source_note}

## Setup
- Model: `speechbrain/spkrec-ecapa-voxceleb` (SpeechBrain 1.1.0)
- Device: `{k['device']}`
- Embedding dim: **{k['dim']}** (ECAPA-TDNN is {k['dim']}d)
{setup_speakers}

## Performance
| metric | value |
|---|---|
| model load (warm cache) | {k['load_s']:.2f}s |
| model load (cold first run, observed) | ~33s (incl. ~80MB HF download) |
| RSS before -> after load | {k['mem_before']:.0f}MB -> {k['mem_after']:.0f}MB (+{k['mem_after']-k['mem_before']:.0f}MB) |
| embedding latency mean | {k['lat_mean']:.1f}ms |
| embedding latency median | {k['lat_med']:.1f}ms |
| embedding latency p90 | {k['lat_p90']:.1f}ms |
| utterances measured | {k['n']} |

**Verdict on latency:** embedding extraction is far cheaper than ASR
(hundreds of ms+), so the FEATURE.md assumption "wait for both, no extra
perceived latency" holds — voiceprint runs in parallel and finishes first.

## Discrimination (cosine similarity)
| pair type | n | min | mean | max |
|---|---|---|---|---|
| same speaker | {len(same)} | {min(same):+.3f} | {statistics.mean(same):+.3f} | {max(same):+.3f} |
| cross speaker | {len(cross)} | {min(cross):+.3f} | {statistics.mean(cross):+.3f} | {max(cross):+.3f} |

- Best separating threshold (this set): **{k['best_t']:.3f}** (acc {k['best_acc']:.0%})
- same-min minus cross-max gap: **{k['gap']:+.3f}** (positive = cleanly separable)

{thresh_head}
- `CLUSTER_THRESHOLD` ≈ **{cluster_t}** — same-session diarization grouping.
- `VERIFY_THRESHOLD` ≈ **{verify_t}** — match against an enrolled voiceprint (stricter).

## Caveats / next
{caveats}
"""
    report_path.write_text(md, encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
