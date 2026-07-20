"""ContextualVolcengineASR 的离线单测。

纯离线、不连网络:只验证 init 请求的 payload 组装(corpus.context 结构、透传、去重截断、
空上下文兼容)。解 gzip 后断言 JSON 结构。
"""
import gzip
import json

from framework.hearing.recognize.backends.volcengine_ctx_asr import (
    ContextualVolcengineASR,
    ContextualVolcengineASRConfig,
    create_init_request,
)


def _decode_request(msg: bytes) -> dict:
    """还原 init 请求 payload:跳过 4+4+4 头,gzip 解压,json 解析。"""
    payload = gzip.decompress(msg[12:])
    return json.loads(payload.decode("utf-8"))


def test_corpus_context_carries_hotwords_and_corrections():
    cfg = ContextualVolcengineASRConfig(
        hotwords=["莫斯", "王世奇", "MOSS"],
        correct_words={"deep seek": "DeepSeek"},
        recent_dialogue=["你好呀", "今天天气不错"],
        boosting_table_id="tbl-123",
    )
    payload = _decode_request(create_init_request("uid", cfg, ))

    corpus = payload["request"]["corpus"]
    assert corpus["boosting_table_id"] == "tbl-123"

    context = json.loads(corpus["context"])
    assert context["hotwords"] == [{"word": "莫斯"}, {"word": "王世奇"}, {"word": "MOSS"}]
    assert context["correct_words"] == {"deep seek": "DeepSeek"}
    assert context["history"] == ["你好呀", "今天天气不错"]

    # 基础请求字段保持不变。
    assert payload["request"]["model_name"] == cfg.model_name
    assert payload["request"]["end_window_size"] == cfg.end_window_size


def test_empty_context_produces_no_corpus_key():
    """没有任何上下文时,请求里不应出现 corpus,与原始(wheel)请求兼容。"""
    cfg = ContextualVolcengineASRConfig()
    payload = _decode_request(create_init_request("uid", cfg, ))
    assert "corpus" not in payload["request"]


def test_hotwords_are_deduped_and_capped():
    cfg = ContextualVolcengineASRConfig(
        hotwords=["a", "a", " a ", "", "b", "c", "d"],
        context_max_hotwords=2,
    )
    payload = _decode_request(create_init_request("uid", cfg, ))
    context = json.loads(payload["request"]["corpus"]["context"])
    # 去重保序("a" 只留一次、空白剔除)后截断到 2 个。
    assert context["hotwords"] == [{"word": "a"}, {"word": "b"}]


def test_recent_dialogue_dropped_when_context_too_long():
    """context JSON 超上限时优先丢最近对话,保住热词。"""
    cfg = ContextualVolcengineASRConfig(
        hotwords=["莫斯"],
        recent_dialogue=["x" * 500, "y" * 500],
        context_max_chars=100,
    )
    payload = _decode_request(create_init_request("uid", cfg, ))
    context = json.loads(payload["request"]["corpus"]["context"])
    assert "history" not in context
    assert context["hotwords"] == [{"word": "莫斯"}]


def test_config_fields_drive_context():
    """热词与最近对话通过 config 字段注入(构造时或 per-utterance 设)。"""
    cfg = ContextualVolcengineASRConfig()
    cfg.hotwords = ["莫斯"]
    cfg.recent_dialogue = ["嗨"]
    assert cfg.hotwords == ["莫斯"]
    assert cfg.recent_dialogue == ["嗨"]
    # 只改一个字段时另一个不清空。
    cfg.hotwords = ["王世奇"]
    assert cfg.hotwords == ["王世奇"]
    assert cfg.recent_dialogue == ["嗨"]
