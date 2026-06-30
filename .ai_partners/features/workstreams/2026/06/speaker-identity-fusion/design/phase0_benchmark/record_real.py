#!/usr/bin/env python
"""Record real utterances for voiceprint threshold calibration.

Robust under Claude Code `!` (no stdin needed): each utterance is gated by a
spoken-countdown, not Enter. Auto-picks a real microphone (skips virtual /
remote-desktop audio devices like Oray/NoMachine which capture silence).

Run once per speaker (different name each time, ideally 2+ real people):

    .../python record_real.py me
    .../python record_real.py friend

Pick a specific mic if needed:
    .../python record_real.py me --device reachy     # Reachy Mini mic (deploy mic)
    .../python record_real.py me --device 2           # by device index
    .../python record_real.py me --list               # just list input devices

Files: real_samples/<speaker>/NN.wav (16kHz mono). Then recalibrate:
    benchmark.py --samples real_samples --report REPORT_real.md
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf
import torch
import torchaudio

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "real_samples"

TARGET_SR = 16000
DURATION = 5.0
N_UTTERANCES = 5

# Names that are NOT real mics (virtual / remote-desktop / loopback).
VIRTUAL_HINTS = ("virtual", "oray", "blackhole", "nomachine", "aggregate",
                 "soundflower", "loopback", "multi-output")

PROMPTS = [
    "现在开始测试，这是第一句，测试一下声音识别效果。",
    "现在是第二句，随便说点什么，看看能不能认出是我。",
    "第三句测试，麦克风收音正常，音量应该够了。",
    "第四句，继续测试声纹，这段话稍微说长一点。",
    "最后一句测试，到这里就录完了，谢谢配合。",
]


def list_input_devices():
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            out.append((i, d["name"], int(d["default_samplerate"])))
    return out


def pick_device(spec: str | None):
    devs = list_input_devices()
    if spec is not None:
        if spec.isdigit():
            idx = int(spec)
            name = sd.query_devices(idx)["name"]
            return idx, name
        for i, name, _ in devs:
            if spec.lower() in name.lower():
                return i, name
        raise SystemExit(f"no input device matching '{spec}'. Available:\n" +
                         "\n".join(f"  [{i}] {n}" for i, n, _ in devs))
    # auto: skip virtual, prefer Reachy (deploy mic), then MacBook built-in.
    real = [(i, n, sr) for i, n, sr in devs
            if not any(h in n.lower() for h in VIRTUAL_HINTS)]
    if not real:
        raise SystemExit("no real (non-virtual) input device found")
    for pref in ("reachy", "macbook"):
        for i, n, _ in real:
            if pref in n.lower():
                return i, n
    return real[0][0], real[0][1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("speaker", nargs="?", default="")
    ap.add_argument("--device", default=None, help="input device index or name substring")
    ap.add_argument("--duration", type=float, default=DURATION)
    ap.add_argument("--count", type=int, default=N_UTTERANCES)
    ap.add_argument("--list", action="store_true", help="list input devices and exit")
    args = ap.parse_args()

    if args.list:
        for i, n, sr in list_input_devices():
            print(f"  [{i}] in_sr={sr}  {n}")
        return 0

    speaker = args.speaker.strip()
    if not speaker:
        print("usage: record_real.py <speaker_name>  (or --list)")
        return 2

    dev_idx, dev_name = pick_device(args.device)
    native_sr = int(sd.query_devices(dev_idx)["default_samplerate"])
    vdir = OUT_DIR / speaker
    vdir.mkdir(parents=True, exist_ok=True)

    print(f"\n== Recording for speaker '{speaker}' ==")
    print(f"device: [{dev_idx}] {dev_name}  (native {native_sr}Hz -> save {TARGET_SR}Hz)")
    print(f"{args.count} utterances, {args.duration:.0f}s each. 看到“开始”再说话。\n")

    for i in range(args.count):
        prompt = PROMPTS[i % len(PROMPTS)]
        print(f"[{i+1}/{args.count}] 准备念：{prompt}")
        for n in (3, 2, 1):
            print(f"    {n} ...", flush=True)
            time.sleep(1.0)
        print("    >>> 开始说话 <<<", flush=True)
        rec = sd.rec(int(args.duration * native_sr), samplerate=native_sr,
                     channels=1, device=dev_idx, dtype="float32")
        sd.wait()
        mono = torch.from_numpy(rec[:, 0].copy())
        if native_sr != TARGET_SR:
            mono = torchaudio.functional.resample(mono, native_sr, TARGET_SR)
        pcm16 = (mono.clamp(-1, 1).numpy() * 32767).astype(np.int16)
        wav = vdir / f"{i:02d}.wav"
        sf.write(str(wav), pcm16, TARGET_SR, subtype="PCM_16")
        peak = int(np.abs(pcm16).max())
        warn = "  ⚠️ 音量过低/疑似静音，换 --device 或离近点" if peak < 1500 else ""
        print(f"    saved {wav.name}  peak={peak}{warn}\n")

    print(f"done -> {vdir}")
    print("两人都录完后跑：benchmark.py --samples real_samples --report REPORT_real.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
