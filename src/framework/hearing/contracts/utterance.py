"""话语契约(议题1 定稿,FEATURE.md Key Decisions)。

双契约各司其职,不做"合三为一":

- **SpeechTopic(wheel 所有,final-only,会话流——"说了什么")**:跨域契约,
  wheel speech_module 的 ghost TTS 侧也发布 role='ghost',TopicWindow 即会话
  窗口。取代它会把 ghost 的话踢出会话上下文。缺字段走子类 HearingSpeechTopic
  扩展(topic_type 不变,pydantic extra=ignore 双向兼容),同步给 wheel 提 PR,
  合入即删子类。
- **UtteranceTopic(hearing 域新建,生命周期观测——"一句话正在发生什么")**:
  收编 TranscriptTopic + SpeakingStateTopic(均为生命周期的投影/消费方倒灌产物)。

final 双发:SpeechTopic 进会话窗口 + UtteranceTopic 关闭生命周期。

设计原则(项目 CLAUDE.md):topic 领域内聚,发布方不关心消费方——每个字段的
存在理由只能是领域事实,不能是"某消费者需要它"。
"""
from __future__ import annotations

from typing import Literal

from ghoshell_moss.core.concepts.topic import TopicModel
from ghoshell_moss.topics.audio import SpeechTopic

__all__ = [
    "UtteranceTopic",
    "HearingSpeechTopic",
]


class UtteranceTopic(TopicModel):
    """一句话的生命周期观测。

    事件流不变式:``started → partial* → (final | aborted)``,恰好一个终态。

    议题1 四个裁决(均以领域事实论证):

    1. aborted 上总线:utterance 被中止是听觉域事实,报告它是领域完整性要求。
    2. started 独立于首个 partial,text 可空:开口是物理事件,出字是 ASR 事件,
       二者时间上可分离(300-800ms);首版实现仍可在首 partial 时发。
    3. channel 用 str 不锁 Literal:role 集合是 capture 层配置产物。
    4. speaker_status 四态:归因结果(命中/匿名/未知/超时略过)是识别层事实。
    """

    utterance_id: str
    kind: Literal["started", "partial", "final", "aborted"]
    text: str = ""                 # partial/final 全量替换;started 可空
    channel: str = ""              # "primary" | "ambient" | …
    speaker_id: str = ""
    speaker_name: str = ""
    speaker_status: Literal["matched", "anonymous", "unknown", "skipped"] = "skipped"
    turn_id: str = ""              # TurnPolicy 拼装的轮次归属(议题3)
    ts_start: float = 0.0          # onset,primary 锚按键时刻
    ts: float = 0.0
    abort_reason: str = ""         # mute_flush | silence_timeout | no_text

    @classmethod
    def topic_type(cls) -> str:
        return "hearing/utterance"

    @classmethod
    def default_topic_name(cls) -> str:
        return "hearing/utterance"


class HearingSpeechTopic(SpeechTopic):
    """SpeechTopic 的 hearing 侧扩展——补 wheel 缺的三字段,零 fork。

    topic_type() 仍返 "speech":wheel 侧用基类还原时 extra=ignore 安全忽略
    新字段,hearing 侧用子类还原拿全。消灭 meta.creator 偷运。
    (同步给 wheel 提 PR 加字段,合入即删本类。)
    """

    channel: str = ""
    turn_id: str = ""
    speaker_status: Literal["matched", "anonymous", "unknown", "skipped"] = "skipped"
