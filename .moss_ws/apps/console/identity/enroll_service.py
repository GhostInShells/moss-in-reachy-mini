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
from ghoshell_moss.core.blueprint.mindflow import Priority, Signal, unique_id
from ghoshell_moss.message import Message

from framework.identity import IdentityService, PersonRegistry, ProfileStore
from framework.identity.attribution.models import ProfileMeta
from framework.identity.person_id import make_person_id
from framework.identity.registry import PersonRef
from framework.mindflow.hold_nucleus import HoldSignalMeta
from framework.identity.attribution import UtteranceAudio, VoiceprintProfile, VoiceprintStore
from framework.identity.attribution.ecapa_backend import EcapaEmbeddingBackend
from moss_in_reachy_mini.scripts.enroll_voice import (
    _ENROLL_PROMPTS,
    _RECORD_SR,
    _next_wav_path,
    _resample_audio,
)

from audio_bus import AudioBus

_logger = logging.getLogger("console.identity.enroll")


class EnrollService:
    def __init__(self, workspace, bus: AudioBus, session=None) -> None:
        # 复用框架注入的 workspace(与 identity_store 同源),不自建 LocalWorkspace。
        self._ws = workspace
        self._identity_storage: Storage = workspace.runtime().sub_storage("identity")
        self._bus = bus
        # matrix.session —— 用来往 mindflow 发 hold 占位信号,录音期间挡住 ASR。
        self._session = session

        self._ready = threading.Event()
        self._backend: EcapaEmbeddingBackend | None = None
        self._identity: IdentityService | None = None

        self._session_lock = threading.Lock()
        self._active_name: str | None = None
        self._seg_index = 0

        # 当前占位包的 id(同 id 首包 incomplete 占住、尾包 complete 解除)。
        self._hold_id: str | None = None
        # 本次弹层里是否真的成功录入过至少一段;决定关闭时是否触发大脑「录入完成」。
        self._session_enrolled = False

    # -- 模型预热(后台线程) --

    def warmup(self) -> None:
        try:
            model_dir = (
                self._ws.runtime().sub_storage("models").sub_storage("speaker").abspath()
            )
            backend = EcapaEmbeddingBackend(model_dir=str(model_dir))
            registry = PersonRegistry(self._identity_storage)
            profiles = ProfileStore(self._identity_storage)
            store = VoiceprintStore(
                identity_storage=self._identity_storage, registry=registry
            )
            self._backend = backend
            self._store = store
            self._registry = registry
            self._profiles = profiles
            self._identity = IdentityService(profiles, None, registry)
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

        assert self._backend is not None and self._identity is not None and self._store is not None
        pcm16 = _resample_audio(raw16, self._bus.sample_rate, _RECORD_SR)
        pcm_f32 = pcm16.astype(np.float32) / 32768.0

        embedding = self._backend.embed(
            UtteranceAudio(pcm=pcm_f32, sample_rate=_RECORD_SR)
        )
        if embedding is None:
            return {"ok": False, "reason": "有声段过短或质量不足(需 ≥0.4s 清晰语音),重试"}

        pid = self._identity.find_by_name(name) or make_person_id(name)
        self._store.enroll(VoiceprintProfile(person_id=pid, embedding=embedding))
        if self._registry.get(pid) is None:
            self._registry.add(PersonRef(person_id=pid))
        profile = self._profiles.load(pid)
        if profile is None:
            self._profiles.create(pid, ProfileMeta(name=name, voice=True), "")
        elif not profile.meta.voice:
            profile.meta.voice = True
            self._profiles.save(profile)
        self._identity._set_cached_name(pid, name)

        voice_dir = Path(
            self._identity_storage.sub_storage(pid).sub_storage("voice").abspath()
        )
        wav_path = _next_wav_path(voice_dir)
        sf.write(str(wav_path), pcm_f32, _RECORD_SR)

        with self._session_lock:
            self._seg_index += 1
            self._session_enrolled = True
        _logger.info("enrolled voice segment for %s (pid=%s) → %s", name, pid, wav_path.name)
        return {"ok": True, "person_id": pid, "wav": wav_path.name, "count": self._seg_index}

    # -- 注意力占位(hold)—— 录音期间挡住 ASR,别让大脑响应提示句 --
    #
    # 关键约束:任何 complete 包都会让 attention 产出一帧(大脑真想一次),空 message
    # 也拦不住(base_attention._loop:complete → 解阻塞 → yield 一帧)。所以「每段 stop」
    # 绝不发 complete —— 整场弹层只持有一个 incomplete 占位锁,只在关闭时 complete 一次,
    # 那一帧正是我们唯一想要的「录入完成」思考。

    def occupy(self) -> None:
        """建立/刷新整场占位锁:发同一个稳定 id 的 incomplete 首包。

        每段录音 start 都调一次:首次建立,之后同 id 重发,刷新 attention 的强度衰减
        计时(base_attention._buffer_impulse 会重置 strength_refreshed_at),让占用
        跨多段录音持续存活。incomplete 只占锁不产帧,所以不会让大脑思考。
        """
        if self._hold_id is None:
            self._hold_id = unique_id()
        self._emit_hold(
            self._hold_id,
            complete=False,
            message=None,
            description="用户正在录入声纹,请勿响应周围语音",
        )

    def notify_done(self) -> None:
        """整个录入弹层关闭:发同 id 的 complete 尾包解除占用。

        录过至少一段 → 带「录入完成」message,触发大脑唯一一帧思考;一段没录 → 空
        complete,仅解锁(会空转一帧,但只在收尾发生一次,不是每段)。
        """
        hold_id = self._hold_id
        self._hold_id = None
        if hold_id is None:
            return
        if self._session_enrolled:
            self._session_enrolled = False
            self._emit_hold(
                hold_id,
                complete=True,
                message="用户刚刚完成了声纹录入。",
                description="声纹录入完成",
            )
        else:
            self._emit_hold(hold_id, complete=True, message=None, description="")

    def _emit_hold(self, hold_id: str, complete: bool, message: str | None, description: str) -> None:
        if self._session is None:
            return
        messages = [Message.new().with_content(message)] if message else []
        sig = Signal(
            id=hold_id,
            name=HoldSignalMeta.signal_name(),
            priority=Priority.ERROR,
            complete=complete,
            messages=messages,
            description=description,
        )
        self._session.add_signal(sig)
