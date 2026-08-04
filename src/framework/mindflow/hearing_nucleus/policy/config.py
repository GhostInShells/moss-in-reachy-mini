"""策略层★打磨区★的配置模型(design/reaction-policy.md §4/§6)。

打磨区四张表(桶/应和词/停止词/ASR 热词)原均在此处,经 MOSS 的 ConfigStore 读取。
2026-07-20 hearing-app-migration 步骤4:AsrHotwordsConfig 随 listener app 自管迁出
(``.moss_ws/apps/sensors/listener/policy/asr_hotwords.py``),本文件剩 ghost policy 四表
(桶/应和词/停止词/分类器),步骤5 迁 framework/mindflow/hearing_policy/。

落地:configs/hearing/*.yml,随仓库版本化,打磨者改盘即改行为。
缓存语义随 ConfigStore(首读入缓存,invalidate 才重读)。
"""
from __future__ import annotations

from typing import ClassVar

from pydantic import Field

from ghoshell_moss.contracts.configs import ConfigType

__all__ = [
    "ReactionBucketsConfig",
    "InterjectWordsConfig",
    "StopWordsConfig",
    "ReactionClassifierConfig",
    "QwenClassifierConfig",
    "StellaClassifierConfig",
]

# configs 下的听觉打磨区子目录。改这里即整体挪窝,conf_name 随之走。
_HEARING = "hearing"


class ReactionBucketsConfig(ConfigType):
    """第一反应分类桶 + 兜底垫话池(§6.1)。"""

    buckets: dict = Field(
        default_factory=dict,
        description="桶 CODE → {desc, egs, emojis, phrases};小模型只选桶,查此表取预制垫话+表情。",
    )
    fallback_fillers: list[str] = Field(
        default_factory=list,
        description="分类失败/超时/关闭时的中性兜底模板(不分桶,随机抽)。",
    )

    @classmethod
    def conf_name(cls) -> str:
        return f"{_HEARING}/reaction_buckets"


class InterjectWordsConfig(ConfigType):
    """句中应和词池 + 情感档 + 节奏窗(§6.3)。"""

    enabled: bool = Field(
        default=True,
        description="是否启用句中应和;False 则 decide() 恒返回 interject=False。",
    )
    words: list[str] = Field(
        default_factory=list,
        description="超短应和词;硬约束:禁含停止词子串(防 TTS 回声自触发打断)。",
    )
    emotions: list[str] = Field(
        default_factory=lambda: ["neutral"],
        description="套在应和词上的软情感档,只取专注倾听者的软档。",
    )
    speech_rates: list[int] = Field(
        default_factory=lambda: [0],
        description="语速扰动池(火山 speech_rate:-50~100);随机匹配,叠加到 voice dict。",
    )
    emojis: list[str] = Field(
        default_factory=list,
        description="Reachy Mini 应和表情池(emoji);与语音应和同步触发,随机抽。",
    )
    first_window: list[float] = Field(
        default_factory=lambda: [3.0, 5.0],
        description="本句有声后首次应和的随机触发窗(秒)[下限, 上限]。",
    )
    repeat_window: list[float] = Field(
        default_factory=lambda: [6.0, 10.0],
        description="之后周期重触发窗(秒)[下限, 上限]。",
    )

    @classmethod
    def conf_name(cls) -> str:
        return f"{_HEARING}/interject_words"


class StopWordsConfig(ConfigType):
    """硬停口令词表(§6.2)。单一来源;运行时单向并入 ASR 热词提示。"""

    words: list[str] = Field(
        default_factory=list,
        description="命中即硬停 ghost;归一化子串匹配。加词需想回声误触发面。",
    )

    @classmethod
    def conf_name(cls) -> str:
        return f"{_HEARING}/stop_words"


class ReactionClassifierConfig(ConfigType):
    """分类器调度层配置:总开关 + 后端选择。

    后端各自的连接/模型参数拆在独立配置(QwenClassifierConfig/StellaClassifierConfig,
    一后端一 yml)——新增后端只需新配置类 + 新 yml + factory 注册,不动本类。
    backend 支持环境变量覆盖: YAML 中写 $REACTION_CLASSIFIER_BACKEND,
    框架自动解析;未设置时回退到代码默认值。
    """

    _DEFAULT_BACKEND: ClassVar[str] = "stella"

    enabled: bool = Field(
        default=True,
        description="是否启用分类器;False 则 classify 恒返回 None(全回退中性模板)。",
    )
    backend: str = Field(
        default="$REACTION_CLASSIFIER_BACKEND",
        description="分类器后端: qwen(LLM 理解型,需 GPU) | stella(embedding 匹配型,纯 CPU)。"
        "支持环境变量 $REACTION_CLASSIFIER_BACKEND 覆盖,按部署硬件条件切换。",
    )

    @classmethod
    def conf_name(cls) -> str:
        return f"{_HEARING}/reaction_classifier"

    def resolve(self, environ: dict[str, str] | None = None) -> "ReactionClassifierConfig":
        resolved = super().resolve(environ=environ)
        # 环境变量未设置时 $VAR 原样保留,回退到代码默认值
        if not resolved.backend or resolved.backend.startswith("$"):
            resolved.backend = self._DEFAULT_BACKEND
        return resolved


class QwenClassifierConfig(ConfigType):
    """Qwen(Ollama)后端连接参数(2026-07-19 收编,原 FILLER_OLLAMA_URL 等 env 退役)。

    url/model 支持环境变量覆盖: 在 YAML 中写成 $REACTION_CLASSIFIER_URL /
    $REACTION_CLASSIFIER_MODEL, 框架自动解析。未设置环境变量时回退到代码默认值。
    """

    _DEFAULT_URL: ClassVar[str] = "http://localhost:11434/api/chat"
    _DEFAULT_MODEL: ClassVar[str] = "qwen2.5:3b"

    url: str = Field(
        default="$REACTION_CLASSIFIER_URL",
        description="Ollama API 端点。支持环境变量 $REACTION_CLASSIFIER_URL 覆盖。",
    )
    model: str = Field(
        default="$REACTION_CLASSIFIER_MODEL",
        description="分类用模型名。改模型前先跑 eval,别凭感觉。支持环境变量 $REACTION_CLASSIFIER_MODEL 覆盖。",
    )
    timeout: float = Field(
        default=1.2,
        description="单次分类硬超时(秒)。垫话是来掩盖延迟的,自己不能变成延迟。",
    )
    keep_alive: str = Field(
        default="30m",
        description="模型常驻内存时长,冷启动 ~9s 会砸在首句垫话上。",
    )

    @classmethod
    def conf_name(cls) -> str:
        return f"{_HEARING}/reaction_classifier_qwen"

    def resolve(self, environ: dict[str, str] | None = None) -> "QwenClassifierConfig":
        resolved = super().resolve(environ=environ)
        # 环境变量未设置时 $VAR 原样保留,回退到代码默认值
        if not resolved.url or resolved.url.startswith("$"):
            resolved.url = self._DEFAULT_URL
        if not resolved.model or resolved.model.startswith("$"):
            resolved.model = self._DEFAULT_MODEL
        return resolved


class StellaClassifierConfig(ConfigType):
    """Stella embedding 后端参数(stella-classifier feature, 2026-07-30)。"""

    model_name: str = Field(
        default="infgrad/stella-base-zh-v3-1792d",
        description="Embedding 模型名,SentenceTransformer 可加载;首次使用自动从 HF 下载 ~400MB。",
    )
    threshold: float = Field(
        default=0.55,
        description="Cosine 阈值,低于则返回 None 走中性兜底。"
        "前提是归一化向量;改值前用 eval --sweep-threshold 曲线定。",
    )
    device: str = Field(
        default="cpu",
        description="推理设备。",
    )
    timeout: float = Field(
        default=1.2,
        description="单次分类硬超时(秒)。生产进程 CPU 忙时(TTS 播放中)单句编码可冲过 800ms。",
    )

    @classmethod
    def conf_name(cls) -> str:
        return f"{_HEARING}/reaction_classifier_stella"

