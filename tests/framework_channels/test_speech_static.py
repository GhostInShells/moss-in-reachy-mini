"""StaticSaySpeechChannelModule 独立单测 —— say 命令归位 <moss_static>。

钉死契约：
- T3a（模块级）：
  1. `say` 命令 `is_dynamic()==False`、`meta().dynamic==False`、`.partial` 复用框架 say_partial。
  2. 静态 doc 不含「当前声音状态/当前音色」两行动态行，含完整音色全量表。
  3. `get_context_messages()` 返回一行实时「当前声音状态 + 当前音色」。
  4. 非 TTS 分支（NullSpeech / 纯 Speech）不构建 say、context 返回 []，swap 为空操作。
- T3b（全链路回归）：真实 CTML `<say>...</say>` 喂进 shell，仍走 partial → 真实
  TTSSpeechStream 播放路径，行为与框架原厂一致。

起真实 shell + mock TTS（PatchedTTSSpeech）驱动。T3a 断言走 module.own_commands() 直接拿命令；
T3b 用 ctml_shell_test 全链路喂 CTML。
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from ghoshell_moss import new_shell_main_channel
from ghoshell_moss.contracts.speech import Speech, TTSInfo
from ghoshell_moss.core.ctml import ctml_shell_test
from ghoshell_moss.core.ctml.shell.ctml_shell import new_ctml_shell

from framework.audio import PatchedTTSSpeech
from framework.channels.speech_static import (
    StaticSaySpeechChannelModule,
    build_static_say_doc,
)


def _make_tts():
    tts = MagicMock()
    tts.start = AsyncMock()
    tts.close = AsyncMock()
    tts.clear = AsyncMock()
    tts.get_info.return_value = TTSInfo(
        sample_rate=16000,
        channels=1,
        audio_format="s16le",
        voice_schema={"speed": "float", "pitch": "str"},
        tones={"default": "默认音色", "warm": "温暖音色"},
    )
    tts.get_voice.return_value = {"speed": 1.0, "pitch": "high"}
    tts.current_tone.return_value = "warm"
    return tts


def _make_speech():
    tts = _make_tts()
    player = MagicMock()
    player.start = AsyncMock()
    player.close = AsyncMock()
    return PatchedTTSSpeech(player=player, tts=tts)


# -- 1. 静态 doc helper（无 shell，最轻量） -----------------------------------


def test_build_static_say_doc_is_stable():
    tts = _make_tts()
    doc = build_static_say_doc(tts)
    assert "你当前的声音状态是" not in doc
    assert "当前的音色是" not in doc
    assert "`warm`: 温暖音色" in doc
    # 静态配置，构建时取一次，两次调用结果一致
    assert build_static_say_doc(tts) == doc


# -- 2. say 命令归位 static（真实 shell + mock TTS） --------------------------


@pytest.mark.asyncio
async def test_say_command_is_static():
    module = StaticSaySpeechChannelModule()
    main = new_shell_main_channel(description="test")
    main.with_module(module)

    shell = new_ctml_shell(main_channel=main, speech=_make_speech())
    async with shell:
        say_cmd = module.own_commands().get("say")
        assert say_cmd is not None, "注入 TTSSpeech 应构建 say"
        assert say_cmd.is_dynamic() is False, "say 应进 <moss_static>"
        assert say_cmd.meta().dynamic is False
        assert say_cmd.partial is not None, "应复用框架 say_partial"
        itf = say_cmd.meta().interface or ""
        assert "你当前的声音状态是" not in itf
        assert "当前的音色是" not in itf
        assert "`warm`: 温暖音色" in itf


@pytest.mark.asyncio
async def test_get_context_messages_carries_live_state():
    module = StaticSaySpeechChannelModule()
    main = new_shell_main_channel(description="test")
    main.with_module(module)

    shell = new_ctml_shell(main_channel=main, speech=_make_speech())
    async with shell:
        ctx = await module.get_context_messages()
        assert len(ctx) == 1
        text = ctx[0].contents[0]["text"]
        assert "当前声音状态" in text
        assert "当前音色" in text
        assert '"speed": 1.0' in text
        assert "`warm`" in text


# -- 3. 非 TTS 分支：swap 为空操作 --------------------------------------------


@pytest.mark.asyncio
async def test_noop_without_tts():
    # 无 speech 注入 -> NullSpeech，不构建 say，context 为空
    module = StaticSaySpeechChannelModule()
    main = new_shell_main_channel(description="test")
    main.with_module(module)

    shell = new_ctml_shell(main_channel=main)
    async with shell:
        assert "say" not in module.own_commands()
        assert await module.get_context_messages() == []


@pytest.mark.asyncio
async def test_noop_with_plain_speech():
    # 纯 Speech（非 TTSSpeech）同样不构建 say、context 为空
    speech = MagicMock()
    speech.start = AsyncMock()
    speech.close = AsyncMock()
    speech.is_running.return_value = True

    module = StaticSaySpeechChannelModule()
    main = new_shell_main_channel(description="test")
    main.with_module(module)

    shell = new_ctml_shell(main_channel=main, speech=speech)
    async with shell:
        assert "say" not in module.own_commands()
        assert await module.get_context_messages() == []


# -- 4. T3b 全链路回归：真实 CTML <say> 驱动 TTS 流式（行为不变） -------------


def _make_full_chain_speech():
    """T3b 专用：真实链路所需的 batch/tts/player 全 mock。

    say_partial 走真实对象链：tts.new_batch -> PatchedTTSSpeech.new_tts_stream
    -> 真实 TTSSpeechStream -> SpeechStream.say()（start_synthesis -> start_play
    -> wait_played）。batch.items() 返回空异步迭代器，play loop 立即完成；
    batch 的 async 方法（start/close/wait_done）必须是 AsyncMock，否则
    `await batch.xxx()` 抛 TypeError。
    """
    tts = _make_tts()
    batch = MagicMock()
    batch.batch_id.return_value = "batch-fullchain"
    batch.feed = MagicMock()
    batch.commit = MagicMock()
    batch.start = AsyncMock()
    batch.close = AsyncMock()
    batch.wait_done = AsyncMock()

    async def _no_items():
        if False:
            yield None  # make it an async generator
    batch.items.return_value = _no_items()

    tts.new_batch = MagicMock(return_value=batch)
    tts.set_voice = MagicMock()
    tts.use_tone = MagicMock()

    player = MagicMock()
    player.start = AsyncMock()
    player.close = AsyncMock()
    player.clear = AsyncMock()
    player.wait_play_done = AsyncMock()

    speech = PatchedTTSSpeech(player=player, tts=tts)
    return tts, batch, player, speech


@pytest.mark.asyncio
async def test_say_full_chain_drives_tts():
    tts, batch, player, speech = _make_full_chain_speech()
    module = StaticSaySpeechChannelModule()
    main = new_shell_main_channel(description="test")
    main.with_module(module)

    # ctml_shell_test 无 speech 参数，用 builder 往容器注入 Speech
    await ctml_shell_test(
        main=main,
        ctml="<say>hello world</say>",
        builder=lambda shell: shell.container.set(Speech, speech),
    )

    # 走 partial：框架 say_partial 里 tts.new_batch(voice, tone) 被调用
    tts.new_batch.assert_called_once()
    # func 的 chunks__.say() 走到真实 SpeechStream 播放路径（play loop 里 wait_play_done）
    player.wait_play_done.assert_awaited_once()
    # 文本真正喂进 TTS 批次（等后台 feed 任务落定后拼起来检查）
    await asyncio.sleep(0.05)
    fed = "".join(c.args[0] for c in batch.feed.call_args_list)
    assert "hello world" in fed
