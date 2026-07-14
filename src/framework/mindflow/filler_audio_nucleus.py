import asyncio
import json
import os
import random
import time
import urllib.request
from typing import List, Optional

from ghoshell_common.contracts import LoggerItf
from ghoshell_container import IoCContainer
from ghoshell_moss.core.blueprint.mindflow import (
    Impulse,
    Nucleus,
    NucleusMeta,
    Priority,
    Signal,
    SignalMeta,
)
from ghoshell_moss.core.mindflow.audio_nucleus import AudioNucleus
from ghoshell_moss.core.mindflow.audio_signal import AudioSignal

__all__ = ["FillerAudioNucleus", "FillerAudioNucleusMeta", "DEFAULT_FILLERS"]

# T2 双通道: ambient = 开放麦(Reachy 板载), 只感知永不响应。
# listener 把通道标签放 Signal.metadata["channel"] 顶层(契约①)。
_AMBIENT_CHANNEL = "ambient"


# Filler 候选 — 纯口头禅/语气词,内容中性、可被大模型续接而不矛盾。
# 它们是 CTML prose,被 shell 当作"说"的内容直接发声;大模型 logos 紧随其后 append。
# 约束:绝不能含具体结论或承诺动作,否则大模型 3~5s 后改口会自相矛盾。
# 这也是 Qwen 生成失败/超时时的兜底。
DEFAULT_FILLERS: List[str] = [
    "嗯……",
    "让我想想，",
    "我看看啊，",
    "好的，",
    "稍等，",
]

# 本地 Qwen(Ollama)配置 — 全部可用环境变量覆盖。
_OLLAMA_URL = os.environ.get("FILLER_OLLAMA_URL", "http://localhost:11434/api/chat")
# 1.5b:多桶分类判别力远好于 0.5b(实测 3 分类 0.5b 仅 50%、1.5b ~83%;桶越多越吃判别力,
# 但 filler 判错无害故可接受)。延迟 ~150ms,相对要掩盖的 3~5s 可忽略。
_QWEN_MODEL = os.environ.get("FILLER_QWEN_MODEL", "qwen2.5:1.5b")
# 硬超时(秒):预热后分类 ~150ms,留足余量;超时即回退模板,绝不拖慢感知。
_QWEN_TIMEOUT = float(os.environ.get("FILLER_QWEN_TIMEOUT", "0.6"))
# keep_alive:让模型常驻内存。冷启动正好砸在要掩盖的场景上,必须保活。
_QWEN_KEEP_ALIVE = os.environ.get("FILLER_QWEN_KEEP_ALIVE", "30m")
# 设为 0 关闭 Qwen,纯走随机模板(便于 A/B 或离线)。
_QWEN_ENABLED = os.environ.get("FILLER_QWEN", "1").strip().lower() not in ("0", "false", "no")

# buffer 容量:T2 双通道下 ambient FINAL 带分钟级 stale 常驻 buffer 等待合并,
# 原默认 5 会被观众闲聊挤掉 primary 的 pending 信号,故调大并留 env 可调。
_BUFFER_SIZE = int(os.environ.get("AUDIO_NUCLEUS_BUFFER_SIZE", "16"))


# Filler 分类桶:小模型只输出一个 CODE,我们查表取该桶的预制垫话 + 表情。
# 根本安全性质:小模型不生成内容、只选格子 —— 判错顶多语气略偏,绝不会蹦出会被大模型
# 随后打脸的具体结论(这正是不让小模型自由生成的原因)。判错无害 → 桶可以做多做细。
# 每桶字段:desc=给模型看的判别说明;emojis=可随机的表情池(见 body.EMOJI_MAP);
#          eg=few-shot 示例;phrases=中性、可被大模型续接的口语垫话池(随机取一句)。
# emojis 硬约束:只能选 move 时长 ≤4s 的(body.EMOJI_MAP 对应的 reachy_mini_emotions/*.json
# 的 time 末值)。filler 是为掩盖 3~5s 延迟,动作必须在窗口内结束,否则会盖过大模型正式回复。
# 因此偏"难过/累/平静/亲昵/害羞"的桶只能退而用最接近的短表情(这些情绪的 move 录得都很长)。
FILLER_BUCKETS: dict = {
    "THINK":     {"emojis": ["🧐", "❓", "❔"],   "eg": "光速是多少",       "desc": "被问到需要动脑想一想才能答的问题",           "phrases": ["让我想想，", "我看看哦，", "唔…我想想，", "让我捋一捋，", "等我想一下，", "这个嘛，", "嗯,我想想哈，", "容我想想，"]},
    "CHECK":     {"emojis": ["🧐", "❔"],         "eg": "帮我查下天气",     "desc": "用户在请求你去查一个外部信息(问天气/时间/价格、找东西),重点是他在要一个答案", "phrases": ["我看看哈，", "让我看看，", "我瞧瞧，", "我瞧瞧啊，", "嗯,我看看，", "等我看下，", "我来看看，", "这个我看下，"]},
    "SAD":       {"emojis": ["😞"],               "eg": "我最近好难过",     "desc": "在倾诉难过、低落、想念这类伤心情绪",           "phrases": ["嗯……", "我懂的，", "别难过，", "我在呢，", "我都懂，", "抱抱，", "别难过呀，", "唉…"]},
    "STRESS":    {"emojis": ["😣", "😤"],         "eg": "我压力好大",       "desc": "在说压力大、被事情压着、烦躁",               "phrases": ["辛苦了，", "别太逼自己，", "我陪着你呢，", "先深呼吸，", "嗯,我懂，", "别急,慢慢来，", "先歇口气，", "我都在呢，"]},
    "HAPPY":     {"emojis": ["😊", "😄"],         "eg": "我今天超开心",     "desc": "在分享开心的、顺心的好事",                   "phrases": ["哇,真好呀，", "嘿嘿，", "哈哈，", "诶,真好，", "哇，", "诶,是吗，", "哦,挺好的，", "真好真好，"]},
    "EXCITED":   {"emojis": ["🤩", "😃", "⚡️", "🥳"], "eg": "我中奖啦",     "desc": "非常兴奋、激动、按捺不住",                   "phrases": ["哇噢！", "诶我也激动了，", "哇，", "诶诶，", "哦哦！", "真的呀，", "嚯，", "哇塞，"]},
    "ACK":       {"emojis": ["👌", "✅"],         "eg": "帮我开个灯",       "desc": "让你直接做一件简单的事(开灯、放歌这类指令)",   "phrases": ["好的，", "没问题，", "这就来，", "收到，", "嗯,好，", "好嘞，", "行，", "这就办，"]},
    "GREET":     {"emojis": ["🤗", "🎊"],         "eg": "你好呀",           "desc": "打招呼、寒暄、问在不在",                     "phrases": ["嗨，", "你好呀，", "嗨呀，", "哈喽，", "诶,你好，", "嗨嗨，", "在呢，", "你好你好，"]},
    "CURIOUS":   {"emojis": ["🧐", "❓"],         "eg": "我跟你说个事",     "desc": "抛出一件有意思的事、勾起好奇,想往下讲",       "phrases": ["哦？", "有点意思哦，", "我好奇了，", "诶,什么呀，", "哦,是吗，", "听着有意思，", "嗯?", "这倒新鲜，"]},
    "SURPRISE":  {"emojis": ["😯", "😮", "😲"],   "eg": "你猜怎么着",       "desc": "说了出乎意料、让人吃惊的事",                 "phrases": ["啊？", "真的假的，", "不会吧，", "这么巧，", "诶?", "哦?", "哇,真的呀，", "嚯，"]},
    "AGREE":     {"emojis": ["🧠", "✅"],         "eg": "你说对吧",         "desc": "在征求附和、寻求认同",                       "phrases": ["嗯嗯，", "可不是嘛，", "我也这么觉得，", "是吧，", "对呀，", "嗯,确实，", "可不，", "是这样，"]},
    "UNSURE":    {"emojis": ["🤷", "❔"],         "eg": "那个啥来着",       "desc": "话很含糊、没说清、像是没听清",               "phrases": ["嗯…？", "你是说，", "我没太懂诶，", "等等，", "嗯?", "诶,你是说，", "等等哈，", "我捋捋啊，"]},
    "CALM":      {"emojis": ["👌"],               "eg": "我好慌",           "desc": "在慌乱、着急、需要被安抚",                   "phrases": ["别急，", "慢慢来，", "没事的，", "别慌，", "嗯,别急，", "没事没事，", "我都在，", "深呼吸，"]},
    "WORRY":     {"emojis": ["😨"],               "eg": "我有点不舒服",     "desc": "说了让人担心的事(身体不适、出状况)",         "phrases": ["诶你还好吗，", "怎么了，", "我有点担心，", "注意身体呀，", "诶,怎么了，", "你没事吧，", "要不要紧啊，", "别硬扛，"]},
    "PLAYFUL":   {"emojis": ["😏", "😄"],         "eg": "我逗你的",         "desc": "在开玩笑、调侃、皮一下",                     "phrases": ["嘿嘿，", "你坏，", "我记下了哦，", "哈，", "嘿，", "哈哈，", "你呀，", "嘿,逗我呢，"]},
    "SHY":       {"emojis": ["😬"],               "eg": "你好可爱",         "desc": "在夸你、说亲昵的话,让你害羞",               "phrases": ["哎呀，", "别这么说啦，", "嘿嘿…谢谢，", "怪不好意思的，", "诶嘿，", "哎呀呀，", "嘿嘿，", "你呀,真是，"]},
    "GRATEFUL":  {"emojis": ["🙏"],               "eg": "谢谢你",           "desc": "在道谢、表达感激",                           "phrases": ["客气啥，", "嗯,不客气，", "哎,应该的，", "嘿嘿，", "小事啦，", "举手之劳，", "别这么说，", "应该的应该的，"]},
    "PROUD":     {"emojis": ["🏆", "😎", "🏅"],   "eg": "我考了第一",       "desc": "在炫耀成果、展示做成的事",                   "phrases": ["厉害呀！", "可以可以，", "真棒，", "哇，", "诶,不错嘛，", "可以呀，", "牛呀，", "真有你的，"]},
    "RESIGNED":  {"emojis": ["😞", "🙄"],         "eg": "唉真没办法",       "desc": "在抱怨无奈、叹气、认了",                     "phrases": ["唉，", "也是没办法呀，", "我懂这种感觉，", "抱抱，", "唉,我懂，", "唉,是啊，", "谁说不是呢，", "慢慢来吧，"]},
    "TIRED":     {"emojis": ["😑"],               "eg": "我好累",           "desc": "在说累了、困了、撑不住",                     "phrases": ["累了吧，", "歇会儿吧，", "辛苦啦，", "早点休息，", "嗯,辛苦了，", "歇歇吧，", "别撑着，", "抱抱，"]},
    "LOVING":    {"emojis": ["🤗", "😊"],         "eg": "我好喜欢你",       "desc": "在表达喜欢、亲近、撒娇",                     "phrases": ["嗯…我也是，", "抱抱，", "我也喜欢和你聊，", "么么，", "嘿嘿，", "我也是呀，", "诶嘿，", "嗯,我也喜欢你，"]},
    "RELIEF":    {"emojis": ["😊"],               "eg": "还好虚惊一场",     "desc": "在说松口气、没事了、虚惊一场",               "phrases": ["那就好，", "还好还好，", "松了口气，", "没事就好，", "嗯,那就好，", "哎,还好，", "好在没事，", "呼，"]},
    "ATTENTIVE": {"emojis": ["🧐"],               "eg": "我跟你讲个长故事", "desc": "要开始讲一段较长的叙述,需要你认真听",       "phrases": ["嗯……", "嗯,好，", "嗯哼，", "嗯嗯，"]},
}

# emotion 命令所在通道。CTML 自闭合标签:<reachy_mini:emotion emoji="🤔"/>
_EMOTION_CHAN = "reachy_mini"

# identity.pin 命令的 CTML 通道路径。identity channel 挂在 main 根下(与 reachy_mini 平级),
# 全路径就是 "identity",不带躯体前缀 —— 换机体也不用改这里。
# nucleus 不持有 identity 对象:拿到当前说话人的名字(msg.name,由 listener 的声纹归因写入)
# 就拼一条 <identity:pin name="X"/> 放在 logos 最前,shell 执行它把此人钉进关注池,下一轮
# LLM 的 identity context_messages 便带上此人的认知。松耦合:靠名字字符串联通,认不出的
# 名字 pin 会被静默忽略(IdentityChannel.pin 守卫)。
_PIN_CHAN = "identity"

# 注入 filler 后写给慢脑的 hint:只陈述事实 —— <executing> 里的话是反射脑已经替它开口说出去的
# (用户已经听到),它的输出会紧接在后面。不加任何禁令,让模型自己顺着接话。
# bad case 的根因:command_logos 其实已通过 <executing> 进了 prompt,但模型不知道那是
# "已出口的开头",于是重起一句。补这条事实即可。
_FILLER_CONTINUATION_HINT = (
    "你刚刚已经通过反射即时开口说了 <executing> 里的内容(可能含一个表情动作),"
    "用户已经听到了,你的输出会紧接在它后面。"
)

# 只陈述事实(与 continuation hint 同原则,不加禁令):用户这句话是语音转写的,可能有
# 同音/近音错别字。让大脑遇到别扭的词按读音结合上下文还原真实意思,别被字面写法带偏。
_ASR_TRANSCRIPT_HINT = (
    "另外,用户这句话是语音识别转写成的文本,可能带同音或近音的错别字;"
    "遇到读起来别扭、不通顺的词,按发音结合上下文理解他真正想说的,别被字面写法带偏。"
)


def _build_classify_system() -> str:
    head = (
        "你是意图分类器。判断用户这句话最贴近下面哪一类,"
        "只输出那个大写 CODE(例如 THINK),别的什么都不要输出。\n"
        "判的是用户想要什么回应,不是句子里冒出了哪个词 —— "
        "只是提到天气/时间却没在问、没在让你做,就不算查询或指令。\n"
    )
    defs = "\n".join(f"{code} = {b['desc']}" for code, b in FILLER_BUCKETS.items())
    shots = "\n".join(f"{b['eg']} → {code}" for code, b in FILLER_BUCKETS.items())
    return head + defs + "\n例子:\n" + shots + "\n"


_FILLER_CLASSIFY_SYSTEM = _build_classify_system()


class FillerAudioNucleus(AudioNucleus):
    """AudioNucleus + 填充语:用本地小模型生成的填充语盖住云端 LLM 延迟。

    在 SPEECH_FINAL 产出的 complete impulse 上填 ``impulse.logos`` —— 一句中性
    口语开场白。``ghost_runtime._run_articulator`` 会在调用大模型思考前,先把
    ``moment.command_logos``(来自 ``impulse.logos``)发给 shell(t0),大模型的
    logos 随后 append 到同一条解释流(t1)。于是用户在 t0 就听到第一声反馈,而非
    等满整个 LLM 往返,产生"秒回"的体感。

    并发约束(关键):
    ``BufferNucleus._process_signal`` 在 ``self._lock`` 内、感知事件循环上构建并派发
    impulse;``_notify_impulse`` 同步调用 ``_notify_cb`` 把 impulse 交给 mindflow。
    Qwen 是 HTTP 调用(预热后 ~150ms),绝不能在锁内/事件循环上同步等待,否则整条
    感知循环被卡住。因此:

    - **incomplete impulse**(SPEECH_STARTED,仅抢注意力)→ 即时派发,不加 filler,
      保证打断零延迟。
    - **complete impulse**(SPEECH_FINAL,带内容)→ 推迟派发:派一个**锁外**异步任务,
      用 ``run_in_executor`` 调 Ollama 把用户话分到 ``FILLER_BUCKETS`` 的某个 CODE(带硬超时),
      按 CODE 查表组装 ``<reachy_mini:emotion emoji="…"/>{垫话}`` 写入 ``impulse.logos`` 再派发
      ——emotion CTML 在前触发表情/动作,纯文本在后被发声。超时/出错回退随机模板。这给
      impulse 增加 ~150ms,但相对被掩盖的 3~5s 完全可忽略,且打断/抢注意力早在 SPEECH_STARTED
      就完成了。

    设计约束:filler 必须是非承诺、可被覆盖的内容(语气词/思考态),绝不含具体结论 ——
    靠"小模型只选 token、不生成内容 + 预制垫话池"保证(判错只是语气略偏,不会穿帮),
    分类失败再回退随机模板兜底。
    """

    def __init__(
        self,
        *,
        fillers: Optional[List[str]] = None,
        qwen_enabled: bool = _QWEN_ENABLED,
        qwen_model: str = _QWEN_MODEL,
        qwen_url: str = _OLLAMA_URL,
        qwen_timeout: float = _QWEN_TIMEOUT,
        qwen_keep_alive: str = _QWEN_KEEP_ALIVE,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._fillers = fillers if fillers is not None else DEFAULT_FILLERS
        self._qwen_enabled = qwen_enabled
        self._qwen_model = qwen_model
        self._qwen_url = qwen_url
        self._qwen_timeout = qwen_timeout
        self._qwen_keep_alive = qwen_keep_alive
        # 已为哪个 impulse.id 排过 filler 任务,避免 beat loop 重复调度。
        self._filler_scheduled_id: Optional[str] = None
        # T2-4: ambient 信号的独立缓冲。不进 self._signals —— 主 buffer 会被
        # pop_impulse 整体清空,而 ghost 常在 primary SPEECH_STARTED(incomplete)
        # 时就 pop,若 ambient 混在主 buffer 里会被连带清掉,等 SPEECH_FINAL 重建
        # impulse 时观众内容已丢失(实测 2026-07-13:问"旁边有人说什么"答"没听到
        # 其他")。side-buffer 只在一条 **complete** impulse 被 pop 后才清。
        self._ambient_signals: List[Signal] = []

    async def __aenter__(self):
        await super().__aenter__()
        # 预热:把模型拉进内存(冷启动 ~9s),否则第一句 filler 必然超时回退。
        if self._qwen_enabled and self._event_loop is not None:
            self._event_loop.create_task(self._warmup())
        return self

    async def _warmup(self) -> None:
        try:
            loop = asyncio.get_running_loop()
            # 预热给足时间(冷加载),与实时 filler 的硬超时分开。
            await loop.run_in_executor(None, self._qwen_call, "你好", 30.0)
            self._logger.info("Filler Qwen warmed up (model=%s)", self._qwen_model)
        except Exception as e:
            self._logger.warning("Filler Qwen warmup failed (将回退模板): %s", e)

    # -- T2 双通道分流:ambient 只感知、永不触发 ---------------------------------

    @staticmethod
    def _signal_channel(signal: Signal) -> str:
        return (signal.metadata or {}).get("channel", "")

    async def _process_signal(self, signal: Signal) -> None:
        """ambient 通道信号分流(T2-4)。

        - ambient SPEECH_STARTED(incomplete)→ 整个丢弃:不入 buffer、不抢注意力、
          不派 interrupt。开放麦的"有人开口"不构成打断理由。
        - ambient SPEECH_FINAL → 只入 ambient side-buffer(不进主 buffer:绕过
          AudioNucleus 的 incomplete 清洗,也不被 incomplete pop 连带清空),
          且不走通知步骤 —— 派发权只属于 primary,ambient 内容随下一个 primary
          impulse 合并进脑。
        - primary / 无标签 → 原有 AudioNucleus 行为不变。
        """
        if self._signal_channel(signal) != _AMBIENT_CHANNEL:
            await super()._process_signal(signal)
            return
        if not signal.complete:
            return
        async with self._lock:
            self._ambient_signals = [s for s in self._ambient_signals if not s.is_stale()]
            if signal.is_stale():
                return
            self._ambient_signals.append(signal)
            if len(self._ambient_signals) > self._buffer_size:
                self._ambient_signals.pop(0)
            # 重建 cache 但绝不通知:主 buffer 里有 pending 的 primary 时,
            # 让它的 impulse 立即带上新 ambient 内容;没有 primary 时
            # _rebuild_impulse 返回 None,peek 也拉不到观众话。
            self._impulse_cache = self._rebuild_impulse()
            self._logger.debug(
                "Ambient FINAL buffered (%d ambient pending, no dispatch)",
                len(self._ambient_signals),
            )

    def pop_impulse(self, impulse: Impulse) -> None:
        """complete impulse 被消费时才连带清 ambient side-buffer。

        incomplete pop(ghost 在 SPEECH_STARTED 就抢注意力)只清主 buffer,
        ambient 内容留到 SPEECH_FINAL 重建的 complete impulse 里送达。
        """
        if impulse is not None and impulse.complete and self.is_running():
            self._event_loop.create_task(self._atomic_clear_ambient())
        super().pop_impulse(impulse)

    async def _atomic_clear_ambient(self) -> None:
        async with self._lock:
            self._ambient_signals.clear()

    # -- 两段式打断:incomplete 也带 interrupt ----------------------------------

    def _rebuild_impulse(self) -> Optional[Impulse]:
        # 父类 AudioNucleus 只在 complete(SPEECH_FINAL)时设 interrupt=True,
        # 机器人要等用户"说完"才闭嘴。这里补上 stage-1:incomplete(SPEECH_STARTED)
        # 也设 interrupt=True,让用户一开口就 shell.clear() 停嘴 + 清 TTS 队列。
        # 关键:只动 interrupt,不碰 thinking_effort —— incomplete 保持正常思考力,
        # 这样 SPEECH_FINAL 的 complete impulse 被同 id 吸收后能正常回话。
        impulse = super()._rebuild_impulse()
        if impulse is None:
            # 主 buffer 无 primary 信号 → 无 impulse。ambient 内容留在
            # side-buffer(长 stale),等下一个 primary 到来时合并。notify、
            # peek(rank 循环直接拉 cache)、心跳 beat 三个出口都经这里,
            # 观众话永远不会独自进入仲裁。
            return None
        if not impulse.complete:
            impulse.interrupt = True

        # T2-4 合并:把 ambient side-buffer 的消息按时间序织进 impulse。
        # 语义核心(id/description/hint/触发者)仍由 primary 决定 ——
        # super() 只从主 buffer 构建,这里只补 messages。
        self._ambient_signals = [s for s in self._ambient_signals if not s.is_stale()]
        if self._ambient_signals:
            merged = sorted(
                [s for s in self._signals if not s.is_stale()] + self._ambient_signals,
                key=lambda s: s.created_at.timestamp(),
            )
            msgs = []
            for s in merged:
                msgs.extend(s.messages)
            impulse.messages = msgs
        return impulse

    # -- 派发拦截:complete impulse 走锁外异步 filler ----------------------------

    def _notify_impulse(self) -> None:
        impulse = self._impulse_cache
        if self._notify_cb is None or impulse is None:
            return

        needs_filler = (
            self._qwen_enabled
            and impulse.complete
            and not impulse.logos
        )
        if needs_filler:
            if impulse.id == self._filler_scheduled_id:
                # 已在生成中,别重复调度,也别提前派发空 logos。
                return
            self._filler_scheduled_id = impulse.id
            self._last_notify_time = time.monotonic()
            self._event_loop.create_task(self._fill_and_notify(impulse))
            return

        # incomplete / 已填好 / Qwen 关闭 → 原样即时派发(关闭时给模板兜底)。
        if self._qwen_enabled is False and impulse.complete and not impulse.logos:
            impulse.logos = self._pin_prefix(impulse) + self._pick_filler(impulse)
        self._notify_cb(impulse)
        self._last_notify_time = time.monotonic()

    async def _fill_and_notify(self, impulse: Impulse) -> None:
        impulse.logos = self._pin_prefix(impulse) + await self._generate_filler(impulse)
        # 告诉慢脑:<executing> 是反射脑已替它开口的开头,顺着接着说;
        # 并提醒用户输入来自 ASR 转写,可能有同音错别字。
        impulse.hint = _FILLER_CONTINUATION_HINT + _ASR_TRANSCRIPT_HINT
        # 锁外可能已被新信号取代或进入冷静期 —— 派发前再校验一次。
        if (
            self._notify_cb is not None
            and not impulse.is_stale()
            and time.monotonic() > self._suppress_until
        ):
            self._notify_cb(impulse)
            self._last_notify_time = time.monotonic()

    # -- filler 生成 -----------------------------------------------------------

    def _pin_prefix(self, impulse: Impulse) -> str:
        """当前说话人有名字时,拼一条 pin CTML 放 logos 最前(否则空串)。

        名字来自 impulse.messages 里 speech 消息的 ``name``(listener 声纹归因写入)。
        nucleus 不判断这名字认不认得——直接 pin,IdentityChannel 那边守卫会把认不出的
        静默忽略。放最前是为了让 shell 先执行 pin,再发声垫话、再进 LLM。
        """
        speaker = self._latest_speaker(impulse)
        if not speaker:
            return ""
        return f'<{_PIN_CHAN}:pin name="{speaker}"/>'

    @staticmethod
    def _latest_speaker(impulse: Impulse) -> str:
        for msg in reversed(impulse.messages or []):
            name = getattr(msg, "name", None)
            if name and name.strip():
                return name.strip()
        return ""

    async def _generate_filler(self, impulse: Impulse) -> str:
        user_text = self._latest_text(impulse)
        try:
            loop = asyncio.get_running_loop()
            raw = await asyncio.wait_for(
                loop.run_in_executor(None, self._qwen_call, user_text, self._qwen_timeout),
                timeout=self._qwen_timeout,
            )
            bucket = self._parse_bucket(raw)
            if bucket is not None:
                return self._render_logos(bucket)
        except asyncio.TimeoutError:
            self._logger.debug("Filler classify timeout (>%.2fs) → 回退模板", self._qwen_timeout)
        except Exception as e:
            self._logger.debug("Filler classify error → 回退模板: %s", e)
        return self._pick_filler(impulse)

    def _render_logos(self, bucket: str) -> str:
        """把命中的桶渲染成一条 CTML logos:emotion 自闭合标签在前,纯文本在后。

        顺序是硬约束:shell 先看到 ``<reachy_mini:emotion .../>`` 触发动作/表情,
        紧接着把后面的纯文本当作"说"的内容发声。emoji 与 phrase 各自从桶里随机取一个,
        让同一类不至于每次都一模一样。
        """
        b = FILLER_BUCKETS[bucket]
        emoji = random.choice(b["emojis"])
        phrase = random.choice(b["phrases"])
        return f'<{_EMOTION_CHAN}:emotion emoji="{emoji}"/>{phrase}'

    def _qwen_call(self, user_text: str, timeout: float) -> str:
        """同步阻塞调用 —— 必须在 run_in_executor 线程里跑,不能在事件循环上。

        让小模型把用户话分到 W/E/N 之一,只输出一个字母。temperature=0 求稳定,
        num_predict 很小够吐一个字母。
        """
        body = {
            "model": self._qwen_model,
            "messages": [
                {"role": "system", "content": _FILLER_CLASSIFY_SYSTEM},
                {"role": "user", "content": user_text or "（用户说了话,但内容暂不可用）"},
            ],
            "stream": False,
            "keep_alive": self._qwen_keep_alive,
            "options": {"num_predict": 8, "temperature": 0.0},
        }
        req = urllib.request.Request(
            self._qwen_url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read())
        return data.get("message", {}).get("content", "")

    @staticmethod
    def _parse_bucket(raw: str) -> Optional[str]:
        """从模型输出里取第一个命中的 CODE;杂物/未命中返回 None。"""
        up = (raw or "").upper()
        for code in FILLER_BUCKETS:
            if code in up:
                return code
        return None

    def _latest_text(self, impulse: Impulse) -> str:
        for msg in reversed(impulse.messages or []):
            getter = getattr(msg, "content_as_string", None)
            try:
                s = getter() if callable(getter) else (getter or "")
            except Exception:
                s = ""
            if s and s.strip():
                return s.strip()
        return (impulse.description or "").strip()

    def _pick_filler(self, impulse: Impulse) -> str:
        if not self._fillers:
            return ""
        return random.choice(self._fillers)


class FillerAudioNucleusMeta(NucleusMeta):
    """生产 FillerAudioNucleus 的工厂。

    name() 返回 "audio_nucleus",与系统默认 ``AudioNucleusMeta`` 同名 —— 利用
    mode manifests 的 dict.update 叠加(同 key 覆盖),替换掉默认音频核。
    factory 参数与默认 ``AudioNucleusMeta`` 对齐,仅多挂填充语。
    """

    def name(self) -> str:
        return "audio_nucleus"

    def description(self) -> str:
        return "audio nucleus with filler logos to mask LLM latency"

    def signals(self) -> List[type[SignalMeta]]:
        return [AudioSignal]

    def factory(self, container: IoCContainer) -> Nucleus:
        return FillerAudioNucleus(
            name="audio_nucleus",
            description="audio nucleus with filler logos",
            target_signal="audio",
            default_prompt="User spoke via voice input. Process the speech.",
            suppress_seconds=0.5,
            buffer_size=_BUFFER_SIZE,
            min_priority=Priority.WARNING,
            pulse_beat_interval=3.0,
            logger=container.force_fetch(LoggerItf),
        )
