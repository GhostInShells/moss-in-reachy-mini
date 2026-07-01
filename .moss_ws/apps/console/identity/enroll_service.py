"""声纹录入后端 —— 与 `scripts/enroll_voice.py` 对齐,但音频源改用总线累积。

复用 enroll_voice 的采集参数与写盘逻辑(`_resample_audio` / `_next_wav_path` /
`_ENROLL_PROMPTS` / `_RECORD_SR`),保证 ECAPA 通路与运行时/离线脚本完全一致——
录音走 AudioBus 攒的那条 audio/pcm(audio_capture 发布,与 listener 同源),停止后
重采样 16k → ECAPA 抽 embedding → `IdentityService.enroll_voice` 写库 + 存 wav。

ECAPA 模型加载慢(torch/speechbrain),放后台线程 warmup;未就绪时接口返回 not-ready。
"""

import logging
import threading
from pathlib import Path

import numpy as np
import soundfile as sf
from ghoshell_moss.contracts import Storage

from framework.identity import IdentityService, PersonRegistry, ProfileStore
from framework.speaker.contracts import UtteranceAudio
from framework.speaker.ecapa_backend import EcapaEmbeddingBackend
from framework.speaker.recognizer import VoiceRecognizer
from moss_in_reachy_mini.scripts.enroll_voice import (
    _ENROLL_PROMPTS,
    _RECORD_SR,
    _next_wav_path,
    _resample_audio,
)

from audio_bus import AudioBus

_logger = logging.getLogger("console.identity.enroll")


class EnrollService:
    def __init__(self, workspace, bus: AudioBus) -> None:
        # 复用框架注入的 workspace(与 identity_store 同源),不自建 LocalWorkspace。
        self._ws = workspace
        self._identity_storage: Storage = workspace.runtime().sub_storage("identity")
        self._bus = bus

        self._ready = threading.Event()
        self._backend: EcapaEmbeddingBackend | None = None
        self._identity: IdentityService | None = None

        self._session_lock = threading.Lock()
        self._active_name: str | None = None
        self._seg_index = 0

    # -- 模型预热(后台线程) --

    def warmup(self) -> None:
        try:
            model_dir = (
                self._ws.runtime().sub_storage("models").sub_storage("speaker").abspath()
            )
            backend = EcapaEmbeddingBackend(model_dir=str(model_dir))
            registry = PersonRegistry(self._identity_storage)
            profiles = ProfileStore(self._identity_storage)
            recognizer = VoiceRecognizer(
                identity_storage=self._identity_storage, registry=registry
            )
            self._backend = backend
            self._identity = IdentityService(profiles, [recognizer], registry)
            self._ready.set()
            _logger.info("EnrollService warmup done (ECAPA ready)")
        except Exception:
            _logger.exception("EnrollService warmup failed")

    def status(self) -> dict:
        return {"ready": self._ready.is_set()}

    # -- 录入会话 --

    def start(self, name: str) -> dict:
        name = (name or "").strip()
        if not name:
            return {"ok": False, "reason": "需要一个真实姓名"}
        if not self._ready.is_set():
            return {"ok": False, "reason": "声纹模型仍在加载,请稍候…"}
        with self._session_lock:
            self._active_name = name
            prompt = _ENROLL_PROMPTS[self._seg_index % len(_ENROLL_PROMPTS)]
            self._bus.start_recording()
        return {
            "ok": True,
            "prompt": prompt,
            "seg_index": self._seg_index + 1,
            "total": len(_ENROLL_PROMPTS),
        }

    def stop(self) -> dict:
        """结束一段录音,抽特征入库。与 enroll_voice 交互循环单段逻辑 1:1。"""
        with self._session_lock:
            name = self._active_name
            self._active_name = None
            raw16 = self._bus.stop_recording()  # int16 @ 总线采样率

        if not name:
            return {"ok": False, "reason": "没有进行中的录入会话"}
        if raw16.size == 0:
            return {"ok": False, "reason": "没录到声音,重试这一段"}

        assert self._backend is not None and self._identity is not None
        pcm16 = _resample_audio(raw16, self._bus.sample_rate, _RECORD_SR)
        pcm_f32 = pcm16.astype(np.float32) / 32768.0

        embedding = self._backend.embed(
            UtteranceAudio(pcm=pcm_f32, sample_rate=_RECORD_SR)
        )
        if embedding is None:
            return {"ok": False, "reason": "有声段过短或质量不足(需 ≥0.4s 清晰语音),重试"}

        pid = self._identity.find_by_name(name)
        pid = self._identity.enroll_voice(name, embedding, person_id=pid)

        voice_dir = Path(
            self._identity_storage.sub_storage(pid).sub_storage("voice").abspath()
        )
        wav_path = _next_wav_path(voice_dir)
        sf.write(str(wav_path), pcm_f32, _RECORD_SR)

        with self._session_lock:
            self._seg_index += 1
        _logger.info("enrolled voice segment for %s (pid=%s) → %s", name, pid, wav_path.name)
        return {"ok": True, "person_id": pid, "wav": wav_path.name, "count": self._seg_index}
