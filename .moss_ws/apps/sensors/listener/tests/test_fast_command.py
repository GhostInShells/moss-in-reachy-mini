"""基3 热词硬停单测: _match_fast_command 归一化命中。"""
import importlib

import config as listener_config
import main as listener_main


def _reload():
    # 词表在 config.py import 时从 env 求值, main 再 from-import —— 必须先
    # reload config 重读 env, 再 reload main 重新绑定。
    importlib.reload(listener_config)
    importlib.reload(listener_main)


def test_default_nine_words_hit():
    for w in [
        "立刻停下", "立即停下", "马上停下", "快停下", "停下",
        "别说了", "不要说了", "先停", "闭嘴",
    ]:
        assert listener_main._match_fast_command(w) == w


def test_punctuation_and_whitespace_normalized():
    assert listener_main._match_fast_command("停 下") == "停下"
    assert listener_main._match_fast_command("停下！") == "停下"
    assert listener_main._match_fast_command("好了好了，别说了。") == "别说了"
    assert listener_main._match_fast_command("你先停，一下") == "先停"


def test_substring_hit_inside_sentence():
    assert listener_main._match_fast_command("请你马上停下来") == "马上停下"


def test_longer_variant_wins_over_bare_stop():
    # 词表顺序: 长变体在前, "立刻停下" 不该被截成 "停下"
    assert listener_main._match_fast_command("立刻停下") == "立刻停下"


def test_no_hit():
    assert listener_main._match_fast_command("今天天气怎么样") is None
    assert listener_main._match_fast_command("") is None
    assert listener_main._match_fast_command("……") is None
    # "停" 单字不在词表 —— 误触发面太大
    assert listener_main._match_fast_command("公交车到站停了") is None


def test_env_append(monkeypatch):
    monkeypatch.setenv("LISTENER_FAST_COMMANDS", "住手, 停止播放")
    _reload()
    try:
        assert listener_main._match_fast_command("请你住手") == "住手"
        assert listener_main._match_fast_command("停止播放") == "停止播放"
        # 默认词表仍在(追加而非替换)
        assert listener_main._match_fast_command("停下") == "停下"
    finally:
        monkeypatch.delenv("LISTENER_FAST_COMMANDS")
        _reload()
