"""Listener App 配置常量 —— 从 main.py 抽出的模块级 env 参数与静态词表。

集中所有 os.environ 读取、默认值与静态词表, 让 main.py 只留运行逻辑。改这里等于改
app 行为。注意: 依赖 env 的常量在 import 时求值一次; 单测若要改 env 后重读, 需先
``importlib.reload`` 本模块再 reload main(见 tests/test_fast_command.py::test_env_append)。
"""
import os
import re

# ASR 期望的采样率 (16kHz 是语音识别的行业标准)
_ASR_SAMPLE_RATE = 16000


def _pipeline_stale_seconds(role: str) -> float:
    """发给 mindflow 的 ASR signal 保鲜期(秒), 按 role 取值。

    LISTENER_SIGNAL_STALE_SECONDS_{ROLE} > LISTENER_SIGNAL_STALE_SECONDS > role 默认。
    primary 默认 3.0 —— 被高优事件压制后堆积的旧语音超期即丢, 避免占用解除后
    积压的旧语音挨个回放去打扰大脑。ambient 默认 300 —— ambient FINAL 只入
    buffer 等下一个 primary impulse 合并进脑, 信号存活必须分钟级, 否则观众话
    在合并前就过期(原 listener_ambient 薄壳的 setdefault=300)。
    """
    v = os.environ.get(f"LISTENER_SIGNAL_STALE_SECONDS_{role.upper()}") if role else None
    if v is None:
        v = os.environ.get("LISTENER_SIGNAL_STALE_SECONDS")
    if v is None:
        v = "300" if role == "ambient" else "3.0"
    return float(v)

# 声纹归属(ECAPA)最多等这么久(秒)。ECAPA 偶发的慢推理不应阻塞
# SpeechTopic 发布 —— 超时就略过归属,speaker 退为 unknown。
_SPEAKER_ATTRIBUTION_TIMEOUT = float(
    os.environ.get("LISTENER_SPEAKER_ATTRIBUTION_TIMEOUT", "0.5")
)

# -- volcengine ASR 上下文注入(仅 volcengine 后端) --
# 携带热词/人名/最近对话给火山大模型 ASR,降低人名、领域词、机器人名字的识别误差。
# LISTENER_ASR_ENABLE_CONTEXT=0 关闭(回退为不带 corpus 的原始请求)。
_ASR_ENABLE_CONTEXT = os.environ.get("LISTENER_ASR_ENABLE_CONTEXT", "1") != "0"
# 逗号分隔的静态热词/领域词,机器人自己的名字也放这里。
_ASR_STATIC_HOTWORDS = [
    w.strip() for w in os.environ.get("LISTENER_ASR_HOTWORDS", "").split(",") if w.strip()
]
# T2-6: 项目术语默认热词——防 "moss→mos/most"、"莫斯→陌生" 类劣化。
# 启动时与已注册人名合并成默认热词表, funasr/volcengine 两后端共用。
_PROJECT_HOTWORDS = [
    "莫斯", "幽灵", "MOSS", "Ghost", "CTML",
    "Reachy", "Reachy Mini",
    "nucleus", "channel", "Matrix", "mindflow", "Cell",
]
# 每轮识别前从 SpeechTopic window 取最近几句对话拼进 context 帮助消歧。0 表示不带对话。
_ASR_CONTEXT_TURNS = int(os.environ.get("LISTENER_ASR_CONTEXT_TURNS", "4"))
# 可选:火山控制台预建热词表 ID。
_ASR_BOOSTING_TABLE_ID = os.environ.get("LISTENER_ASR_BOOSTING_TABLE_ID", "")

# -- T2-5 压制开放麦 --
# primary started 事件的回溯 onset 补偿(秒): 流式 ASR 首个 partial 比真实开口
# 晚 ~1s, 非对话态首句(无 mic_open 锚点)把区间起点往前扩这么多。
_SUPPRESS_LEAD = float(os.environ.get("LISTENER_SUPPRESS_LEAD", "1.0"))

# -- T3 契约① 能量电平 --
# MicLevelTopic 的最小发布间隔(秒), ~10Hz。
_MIC_LEVEL_INTERVAL = 0.1

# -- 基3 快速响应: 热词硬停 (MVP 档) --
# partial 命中停止词即发 fast_command 信号(Priority.CRITICAL, complete),
# FastCommandNucleus 映射为中断+TTS 停; 命中句的 SPEECH_FINAL 照常放行,
# 慢脑自然回短确认。词表 = MOSShell PR#98 九词, LISTENER_FAST_COMMANDS
# (逗号分隔)追加; LISTENER_FAST_COMMAND_ENABLE=0 整体关闭。仅 primary。
_FAST_COMMAND_ENABLE = os.environ.get("LISTENER_FAST_COMMAND_ENABLE", "1") != "0"
_FAST_COMMAND_STOP_WORDS = [
    "立刻停下", "立即停下", "马上停下", "快停下", "停下",
    "别说了", "不要说了", "先停", "闭嘴",
]
_FAST_COMMAND_WORDS = list(dict.fromkeys(
    _FAST_COMMAND_STOP_WORDS
    + [w.strip() for w in os.environ.get("LISTENER_FAST_COMMANDS", "").split(",") if w.strip()]
))
# 迟到的停止令作废: 信号超过这个秒数未被消费即 stale。
_FAST_COMMAND_STALE_SECONDS = 2.0
# 归一化: 去掉标点/空白等非文字字符(\w 含汉字), 再做子串命中。
_FAST_COMMAND_STRIP_RE = re.compile(r"[\W_]+")

# -- 句中应和 (backchannel, m1-voice-track) --
# 用户开麦长说话超过首触发窗后发 backchannel 信号, ghost 侧 BackchannelNucleus
# 直发 shell 说短应和(嗯/对/是的), 不产 impulse 不进仲裁。仅 primary/单实例,
# 且契约③ 状态为 listening 时才触发(机器人 thinking/speaking/interrupted 不应和)。
# 首触发落在说话开始后 3~5s, 之后每 6~10s 周期重触发(uniform jitter);
# partial ~1s 一次的粒度是天然的额外 jitter。LISTENER_BACKCHANNEL_ENABLE=0 关闭。
_BACKCHANNEL_ENABLE = os.environ.get("LISTENER_BACKCHANNEL_ENABLE", "1") != "0"
_BACKCHANNEL_FIRST_WINDOW = (3.0, 5.0)
_BACKCHANNEL_REPEAT_WINDOW = (6.0, 10.0)
# 应和讲究即时: 超过这个秒数未被消费即 stale, 不补说。
_BACKCHANNEL_STALE_SECONDS = 1.5
