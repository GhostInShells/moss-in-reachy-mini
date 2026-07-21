"""交互式离线声纹录入：开麦克风、回车控制起止，让用户现场说话录入声纹。

录入只在这里写盘，运行时(listener)只读。与人脸的 ``train_face.py`` 对称——人脸从
图片录，声纹现场录音。每段录音抽 ECAPA embedding 增量平均进
``identity/{pid}/embeddings/voice_ecapa.json``，原始 wav 存
``identity/{pid}/voice/`` 供换模型时重算(类比人脸的 ``faces/``)。

用法:
    # 交互式录音录入(新人或给已有人追加声纹)
    python -m moss_in_reachy_mini.scripts.enroll_voice 李滨
    python -m moss_in_reachy_mini.scripts.enroll_voice        # 不带名字则交互询问

    # 换模型后从已存 wav 重算 embedding(不录音)
    python -m moss_in_reachy_mini.scripts.enroll_voice --rebuild 李滨
    python -m moss_in_reachy_mini.scripts.enroll_voice --rebuild   # 重算所有人

录音手感:按回车开始一段、再按回车停止;一段录完可继续录下一段或结束。多段增量平均
更鲁棒。每段需 ≥0.4s 有声段(ECAPA 静音门),过短/噪声会被跳过、不计入。
"""

import argparse
import logging
import math
import time
from pathlib import Path
from typing import List, Optional

import miniaudio
import numpy as np
import soundfile as sf
from scipy import signal
from ghoshell_moss.contracts import LocalWorkspace, Storage
from ghoshell_moss.contracts.audio import AudioCaptureConfig

from framework.identity import IdentityService, PersonRegistry, ProfileStore
from framework.identity.attribution import UtteranceAudio, VoiceprintProfile, VoiceprintStore
from framework.identity.attribution.ecapa_backend import EcapaEmbeddingBackend
from framework.identity.attribution.embedding import SpeakerEmbeddingBackend
from framework.identity.models import ProfileMeta
from framework.identity.person_id import make_person_id
from framework.identity.registry import PersonRef

# .moss_ws 在仓库根目录下；本文件路径为 src/moss_in_reachy_mini/scripts/enroll_voice.py
_MOSS_WS = Path(__file__).resolve().parents[3] / ".moss_ws"

# 录入必须和运行时 listener 走同一条采集通路,否则跨设备/跨采样率 ECAPA 余弦会塌到 ~0.3。
# 运行时用 miniaudio + AudioCaptureConfig(默认 44100Hz)采集,再重采样到 16k 喂 ECAPA,这里逐字复刻。
_CAPTURE = AudioCaptureConfig()
_RECORD_SR = 16000  # ECAPA 目标采样率,采集后重采样到这里
_AUDIO_SUFFIXES = {".wav", ".flac", ".ogg"}

# 录入提示句:音素覆盖广、长度适中(读完约 5~8s,够 ECAPA 抽稳定声纹)。
# 给定句子比"随便说"更一致 —— 避免有人只说"你好"这种过短样本,质心更鲁棒。
_ENROLL_PROMPTS = [
    "今天天气不错，我们出去走走，顺便买点东西。",
    "人工智能正在悄悄改变我们的生活和工作方式。",
    "请你帮我把桌上那本蓝色封面的书递过来。",
    "春天来了，公园里的花都开了，看上去非常漂亮。",
    "这个机器人能听懂我说话，还会认真回答我的问题。",
    "周末的早晨，我喜欢泡一杯热咖啡，安静地读会儿书。",
]


def _resample_audio(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """重采样到目标采样率,与 listener main.py 的 _resample_audio 实现一致(resample_poly)。"""
    if orig_sr == target_sr:
        return samples
    g = math.gcd(orig_sr, target_sr)
    up = target_sr // g
    down = orig_sr // g
    return signal.resample_poly(samples.astype(np.float32), up, down).astype(np.int16)


# --- 麦克风录音(回车控制起止;走 miniaudio,与运行时同源) -------------------

def _record_until_enter() -> Optional[np.ndarray]:
    """按回车开始、再按回车停止。走 miniaudio(同运行时)采 int16,重采样到 16k
    返回单声道 float32 PCM(无声返回 None)。"""
    input("  ▶ 按回车开始录音…")
    frames: List[np.ndarray] = []

    def _gen():
        while True:
            data = yield
            frames.append(np.frombuffer(data, dtype=np.int16).copy())

    gen = _gen()
    next(gen)
    # device_id 不指定 → 默认输入设备:与运行时一致(其 _find_device 在本版 miniaudio 上
    # 枚举失败回退默认,blackhole pattern 实为死代码),保证 enroll/verify 同一条通路。
    capture = miniaudio.CaptureDevice(
        input_format=miniaudio.SampleFormat.SIGNED16,
        nchannels=_CAPTURE.channels,
        sample_rate=_CAPTURE.sample_rate,
        buffersize_msec=_CAPTURE.frame_duration_ms,
    )
    capture.start(gen)
    input("  ⏺ 录音中… 再按回车停止。")
    capture.stop()
    capture.close()

    if not frames:
        return None
    raw16 = np.concatenate(frames).reshape(-1).astype(np.int16)  # @capture sr
    if raw16.size == 0:
        return None
    pcm16 = _resample_audio(raw16, _CAPTURE.sample_rate, _RECORD_SR)  # @16k int16
    return pcm16.astype(np.float32) / 32768.0


def _next_wav_path(voice_dir: Path) -> Path:
    voice_dir.mkdir(parents=True, exist_ok=True)
    existing = [p for p in voice_dir.iterdir() if p.suffix.lower() in _AUDIO_SUFFIXES]
    ts = time.strftime("%Y%m%d_%H%M%S")
    return voice_dir / f"{len(existing) + 1:03d}_{ts}.wav"


def _ensure_profile(
    identity: IdentityService,
    registry: PersonRegistry,
    profile_store: ProfileStore,
    name: str,
    pid: str,
) -> None:
    """确保 person_id 在 registry + profile 存在且 voice 标记为 True。"""
    if registry.get(pid) is None:
        registry.add(PersonRef(person_id=pid))
    profile = profile_store.load(pid)
    if profile is None:
        profile_store.create(pid, ProfileMeta(name=name, voice=True), "")
    elif not profile.meta.voice:
        profile.meta.voice = True
        profile_store.save(profile)
    identity._set_cached_name(pid, name)


def _interactive_enroll(
    backend: SpeakerEmbeddingBackend,
    identity: IdentityService,
    store: VoiceprintStore,
    registry: PersonRegistry,
    profile_store: ProfileStore,
    identity_storage: Storage,
    name: str,
) -> None:
    """交互式循环:录一段 → 抽特征 → enroll + 存 wav → 问是否继续。"""
    pid: Optional[str] = identity.find_by_name(name)
    enrolled = 0
    total = len(_ENROLL_PROMPTS)
    print(f"\n开始为「{name}」录入声纹。请按提示逐句朗读，至少读完 {total} 句更鲁棒。")
    while True:
        prompt = _ENROLL_PROMPTS[enrolled % total]
        print(f"\n第 {enrolled + 1} 段 · 请朗读这句：「{prompt}」")
        pcm = _record_until_enter()
        if pcm is None:
            print("  ✗ 没录到声音，重试这一段。")
            continue
        embedding = backend.embed(UtteranceAudio(pcm=pcm, sample_rate=_RECORD_SR))
        if embedding is None:
            print("  ✗ 有声段过短或质量不足（需 ≥0.4s 清晰语音），这段不计入，重试。")
            continue

        pid = pid or identity.find_by_name(name) or make_person_id(name)
        store.enroll(VoiceprintProfile(person_id=pid, embedding=embedding))
        _ensure_profile(identity, registry, profile_store, name, pid)
        voice_dir = Path(identity_storage.sub_storage(pid).sub_storage("voice").abspath())
        wav_path = _next_wav_path(voice_dir)
        sf.write(str(wav_path), pcm, _RECORD_SR)
        enrolled += 1
        print(f"  ✓ 第 {enrolled} 段已录入 (person_id={pid})，原始音频存 {wav_path.name}")

        remaining = total - enrolled
        tip = f"还有 {remaining} 句建议读完" if remaining > 0 else "已读完整组，可继续追加"
        if input(f"  继续下一句？（{tip}）[Y/n] ").strip().lower() in ("n", "no"):
            break

    if enrolled:
        print(f"\n完成：{name} 共录入 {enrolled} 段声纹 (person_id={pid})。")
    else:
        print(f"\n未录入任何声纹（{name}）。")


# --- 从已存 wav 重算(换模型用,不录音) -------------------------------------

def _collect_audio(d: Path) -> List[Path]:
    if not d.is_dir():
        return []
    return sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in _AUDIO_SUFFIXES)


def _read_pcm(path: Path) -> Optional[UtteranceAudio]:
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    except Exception as e:
        print(f"  Skipped {path.name}（无法读取: {e}）")
        return None
    if data.ndim > 1:
        data = data.mean(axis=1).astype(np.float32)
    return UtteranceAudio(pcm=np.ascontiguousarray(data, dtype=np.float32), sample_rate=int(sr))


def _rebuild_person(
    backend: SpeakerEmbeddingBackend,
    identity: IdentityService,
    store: VoiceprintStore,
    registry: PersonRegistry,
    profile_store: ProfileStore,
    name: str,
    person_id: str,
    voice_dir: Path,
) -> None:
    """从 voice/ 现成 wav 重算:有 wav 才先 remove 旧 embedding 再逐条重录;无则跳过。"""
    files = _collect_audio(voice_dir)
    if not files:
        print(f"Skip {name} (person_id={person_id}): {voice_dir} 下无音频，保留既有 embedding")
        return
    print(f"Rebuilding {name} (person_id={person_id}) from {len(files)} clips...")
    store.remove(person_id)
    count = 0
    for audio_path in files:
        utterance = _read_pcm(audio_path)
        if utterance is None:
            continue
        embedding = backend.embed(utterance)
        if embedding is None:
            print(f"  Skipped {audio_path.name}（有声段过短或质量不足）")
            continue
        store.enroll(VoiceprintProfile(person_id=person_id, embedding=embedding))
        _ensure_profile(identity, registry, profile_store, name, person_id)
        count += 1
        print(f"  Added {audio_path.name}")
    print(f"  Rebuilt {count} clips for {name}")


def main():
    from dotenv import load_dotenv

    load_dotenv(_MOSS_WS / ".env")
    logging.basicConfig(level=logging.INFO)
    ws = LocalWorkspace(str(_MOSS_WS))

    parser = argparse.ArgumentParser(description="交互式声纹录入 / 从样本重算")
    parser.add_argument("name", nargs="?", default=None, help="要录入的人名（缺省交互询问）")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="不录音，从 identity/{pid}/voice/ 现成 wav 重算 embedding（换模型用）。"
             "给 name 则重算该人，否则重算所有人。",
    )
    args = parser.parse_args()

    speaker_model_dir = ws.runtime().sub_storage("models").sub_storage("speaker").abspath()
    backend = EcapaEmbeddingBackend(model_dir=str(speaker_model_dir))

    identity_storage: Storage = ws.runtime().sub_storage("identity")
    registry = PersonRegistry(identity_storage)
    profile_store = ProfileStore(identity_storage)
    store = VoiceprintStore(identity_storage=identity_storage, registry=registry)
    identity = IdentityService(profile_store, None, registry)

    print(f"Workspace: {_MOSS_WS}")
    print("Backend: embeddings=voice_ecapa.json (ECAPA-TDNN 192d)")

    def voice_dir(pid: str) -> Path:
        return Path(identity_storage.sub_storage(pid).sub_storage("voice").abspath())

    def name_of(pid: str) -> str:
        prof = profile_store.load(pid)
        return prof.meta.name if prof is not None and prof.meta.name else pid

    if args.rebuild:
        if args.name is not None:
            pid = identity.find_by_name(args.name)
            if pid is None:
                print(f"'{args.name}' 不在身份库中（按姓名没找到 person_id）")
                return
            _rebuild_person(
                backend, identity, store, registry, profile_store,
                args.name, pid, voice_dir(pid),
            )
            return
        refs = registry.list()
        if not refs:
            print("身份库为空（persons.jsonl 无记录）")
            return
        for ref in refs:
            _rebuild_person(
                backend, identity, store, registry, profile_store,
                name_of(ref.person_id), ref.person_id, voice_dir(ref.person_id),
            )
        return

    # 默认：交互式录音录入。
    name = args.name or input("要录入谁的声纹？请输入姓名：").strip()
    if not name:
        print("没有姓名，取消。")
        return
    _interactive_enroll(backend, identity, store, registry, profile_store, identity_storage, name)


if __name__ == "__main__":
    main()
