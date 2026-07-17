"""BaseTTSSpeech 的补丁子类 —— clear() 时把 clear 传导到 TTS 引擎.

真正的修复属于 wheel 的 BaseTTSSpeech.clear() 本身 (在 mosshell 里), 本文件只是
在 wheel 修好前的临时补丁, 故名 Patched 而非另立设计。

wheel 的 BaseTTSSpeech.clear() 只清 _outputted 文本记账, 不调 tts.clear():
打断前已 commit 的 TTS batch 成为僵尸, 继续占用唯一一条串行合成连接,
打断后的新语音被队头阻塞 (2026-07-16 真机: 停下热词的「好。」确认迟到 13s,
期间 FATAL 回合防守把用户后续讲话整句丢弃)。
wheel 修复 clear 传导后本文件可删, manifests/providers.py 换回
TTSSpeechServiceProvider 即可 (tts.clear() 幂等, 多调一次无害)。
"""

from ghoshell_container import INSTANCE, IoCContainer, Provider
from ghoshell_moss.contracts.logger import LoggerItf
from ghoshell_moss.contracts.speech import Speech, StreamAudioPlayer, TTS
from ghoshell_moss.core.speech import BaseTTSSpeech

__all__ = ["PatchedTTSSpeech", "PatchedTTSSpeechProvider"]


class PatchedTTSSpeech(BaseTTSSpeech):
    async def clear(self) -> list[str]:
        outputted = await super().clear()
        if self.is_running():
            await self.tts().clear()
        return outputted


class PatchedTTSSpeechProvider(Provider[Speech]):
    def singleton(self) -> bool:
        return True

    def factory(self, con: IoCContainer) -> INSTANCE:
        return PatchedTTSSpeech(
            logger=con.force_fetch(LoggerItf),
            player=con.force_fetch(StreamAudioPlayer),
            tts=con.force_fetch(TTS),
        )
