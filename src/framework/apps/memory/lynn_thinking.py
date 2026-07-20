"""Lynn shared Anthropic thinking configuration helpers."""

from __future__ import annotations

import os

from anthropic.types.beta import (
    BetaThinkingConfigAdaptiveParam,
    BetaThinkingConfigDisabledParam,
)
from ghoshell_moss.contracts.logger import get_moss_logger
from ghoshell_moss.core.blueprint.mindflow import ThinkingEffort
from pydantic_ai.models.anthropic import AnthropicModelSettings

DEFAULT_THINKING_ENV = "LYNN_DEFAULT_THINKING"
INTERLEAVED_ENV = "LYNN_ENABLE_INTERLEAVED_THINKING"
FLASH_MODEL_ENV = "LYNN_FLASH_MODEL"

TRUTHY = {"1", "true", "yes", "on"}
THINKING_OFF = "off"
THINKING_EFFORTS = ("low", "medium", "high", "max")
# max_tokens 是 thinking+正文的总上限: max 档实测思考吃到 27k, 给不足会
# "想满 max_tokens 后正文零字".
THINKING_MAX_TOKENS = 32000
INTERLEAVED_BETA = "interleaved-thinking-2025-05-14"


def env_enabled(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in TRUTHY


def default_thinking() -> str:
    value = os.environ.get(DEFAULT_THINKING_ENV, "").strip().lower()
    if not value or value == THINKING_OFF:
        return THINKING_OFF
    if value in THINKING_EFFORTS:
        return value
    get_moss_logger().warning(
        "[lynn] %s=%r is not one of off/low/medium/high/max — treated as off",
        DEFAULT_THINKING_ENV, value,
    )
    return THINKING_OFF


def default_model_settings(
    default: str,
    *,
    interleaved: bool = False,
    disable_when_off: bool = True,
) -> AnthropicModelSettings:
    """Build baked model settings for Lynn-style default thinking.

    ``disable_when_off=False`` is used by the reflection side-channel: some
    Anthropic-compatible models reject an explicit disabled config, so the
    reflector keeps the same adaptive/effort mechanism as the main flow without
    sending ``type=disabled``.
    """
    if default == THINKING_OFF and disable_when_off:
        return AnthropicModelSettings(
            anthropic_thinking=BetaThinkingConfigDisabledParam(type="disabled"),
        )

    settings = AnthropicModelSettings(
        max_tokens=THINKING_MAX_TOKENS,
        anthropic_thinking=BetaThinkingConfigAdaptiveParam(type="adaptive"),
    )
    if default != THINKING_OFF:
        settings["anthropic_effort"] = default
    if interleaved:
        # 官方端点在 tool 循环间保留思考; anthropic 兼容端点
        # (如 DeepSeek) 会忽略陌生 beta header, 无害.
        settings["anthropic_betas"] = [INTERLEAVED_BETA]
    return settings


def effort_model_settings(effort: ThinkingEffort) -> AnthropicModelSettings | None:
    """thinking_effort → per-call model settings."""
    if effort == "":
        return None
    # flash 的模型路由在 articulate 里做; settings 一律关 thinking。
    # per-call 与烘焙默认是键级合并, anthropic_effort=None 显式中和默认档位。
    if effort in ("none", "flash"):
        return AnthropicModelSettings(
            anthropic_thinking=BetaThinkingConfigDisabledParam(type="disabled"),
            anthropic_effort=None,
        )
    return AnthropicModelSettings(
        max_tokens=THINKING_MAX_TOKENS,
        anthropic_thinking=BetaThinkingConfigAdaptiveParam(type="adaptive"),
        anthropic_effort=effort,
    )
