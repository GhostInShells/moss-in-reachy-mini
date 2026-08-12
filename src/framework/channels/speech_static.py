"""StaticSaySpeechChannelModule —— 把 say 命令从 <moss_dynamic> 归位到 <moss_static>。

框架的 SpeechChannelModule 把 say 的 doc 传成 say_doc 函数（每次读实时 voice/tone），
PyCommand 因此推导出 _is_dynamic_itf=True，say 进 <moss_dynamic>。这里用静态 doc
重建同名命令替换进 self._own_commands["say"]，使 doc 不再是 callable，进 <moss_static>；
实时声音状态改走 get_context_messages() 留在 <moss_dynamic> 的 <context> 里。
"""
import json

from ghoshell_moss.contracts.speech import SpeechStream, TTSSpeech
from ghoshell_moss.core.concepts.command import PyCommand
from ghoshell_moss.core.speech import SpeechChannelModule
from ghoshell_moss.message import Message


def build_static_say_doc(tts) -> str:
    """静态 say 命令说明：voice schema + 音色全量表 + CTML 提示，不含实时状态。

    以框架 say_doc()（speech_module.py:91-110）为模板，删掉「当前声音状态/当前音色」
    两行动态行；voice_schema / tones 是静态配置，构建时取一次。
    首行声明说/想契约：要发声必须用 <say>，标签外文字（裸文本）不会被念出来。
    """
    info = tts.get_info()
    voice_schema_str = json.dumps(info.voice_schema, ensure_ascii=False, indent=0)
    tone_descriptions = [f"`{tone}`: {description}" for tone, description in info.tones.items()]
    tone_descriptions_str = ";".join(tone_descriptions)
    return (
        "使用指定的声音状态说话. 要发声必须用 <say>, 标签外文字不会被念出来. \n" +
        f":param voice: 声音的速度, 音调等. json 结构, json schema 是 {voice_schema_str}\n "
        f"  使用 CTML 调用时, voice 必须是 JSON 字符串, 例如: voice:dict=\"{{'speed': 1.0, 'pitch': 'high'}}\"\n"
        f":param as_default: 将本轮设置的声音状态变成默认.\n"
        f":param chunks__: 你说话的文本内容. \n"
        f":param tone: 切换使用的音色. 默认为当前音色\n"
        f"  当前可以使用的音色: {tone_descriptions_str}\n"
    )


class StaticSaySpeechChannelModule(SpeechChannelModule):
    """SpeechChannelModule 子类：只把 say 换成静态 doc 的同名命令，TTS 逻辑原样复用。

    依赖框架私有属性 self._own_commands（轻微耦合，框架改名需跟随）。若框架将来把
    say_doc 改为静态，此覆盖应退役，回到框架原厂行为。
    """

    async def on_startup(self) -> None:
        await super().on_startup()  # 框架真实构建 say + content，存入 self._own_commands
        say_cmd = self._own_commands.get("say")
        if say_cmd is None:
            return  # 非 TTS 分支（NullSpeech / 纯 Speech）没有 say，不覆盖

        async def say(chunks__, voice: dict | None = None, as_default: bool = False, tone: str = "") -> None:
            if not isinstance(chunks__, SpeechStream):
                raise ValueError("System error: Chunks is not prepared")
            await chunks__.say()

        # 复用框架原 say_partial（TTS 流式逻辑），只重声明 func（4 行，public 契约优先）
        self._own_commands["say"] = PyCommand(
            say,
            name="say",
            doc=build_static_say_doc(self._speech.tts()),
            partial=say_cmd.partial,
        )

    async def get_context_messages(self) -> list[Message]:
        speech = self._speech
        if speech is None or not isinstance(speech, TTSSpeech):
            return []
        tts = speech.tts()
        return [Message.new(tag="").with_content(
            f"当前声音状态: {json.dumps(tts.get_voice(), ensure_ascii=False)}；"
            f"当前音色: `{tts.current_tone()}`"
        )]


async def _silent_content(chunks__=None):
    """
    裸文本是内心推导/思考，只会被记录，不会被念出来。要说给人听的话，必须写进 <say>。

    **不要在思考中出现特殊字符**
    错误，输出ctml：
    1. 我先调用`<foo/>`看看返回什么。
    2. 改用 `<desktop:layout .../>`。

    错误，输出&：
    1. a&b

    错误，输出引号：
    1. "xxx"
    2. 'yyy'

    """
    if chunks__ is None:
        return None
    async for _ in chunks__:
        pass
    return None


def install_silent_content(main) -> None:
    """把 __content__ 换成静默版（build 期 override=True 抢注）。

    shell 启动时用 override=False 注册说话版 __content__（ctml_shell.py:257），
    module 命令合并不覆盖已存在名字（py_channel.py:777）——只能在这里以
    main build 期 override=True 抢注，静默版才生效，说话唯一路径收敛到 <say>。
    """
    main.build.command(name="__content__", override=True)(_silent_content)
