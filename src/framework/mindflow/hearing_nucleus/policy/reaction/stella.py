"""Stella embedding 反应分类器——匹配型后端(stella-classifier feature, 2026-07-30)。

与 Qwen(理解型)互为可切换后端:条目级最近邻匹配 + 桶内 max-pooling,
返回桶 CODE。数据源是 configs/hearing/reaction_entries.csv(项目唯一反应
分类标注源,兼评测集)。技术评审(2026-07-29)实测 M1 上单句 ~18ms、
CPU 常驻 ~400MB,不抢 GPU,适合低配部署。

并发约束:encode 是同步阻塞计算,classify() 在专用单线程 executor 里跑 + config
timeout 硬超时——绝不阻塞感知事件循环(低配设备编码可能几百 ms),也不与
默认 executor 的 topic 回调排队竞争。
降级语义与 Qwen 对齐:warmup 失败(如离线下载不了模型)只 warning +
置 disabled,classify 恒返回 None 走中性兜底,绝不让 HearingNucleus 起不来。
"""
from __future__ import annotations

import asyncio
import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ghoshell_moss.contracts.configs import ConfigStore
from ghoshell_moss.contracts.logger import get_moss_logger

from framework.mindflow.hearing_nucleus.policy.config import (
    ReactionClassifierConfig,
    StellaClassifierConfig,
)
from framework.mindflow.hearing_nucleus.policy.reaction.classifier import ReactionClassifier

__all__ = ["StellaClassifier", "ENTRIES_CONF_NAME", "load_entries_csv"]

# workspace logging.yml 只给 moss logger 配 handler,模块级 logger 的日志在
# 生产进程里落不了盘——分类器的可观测性必须走 moss logger。
_log = get_moss_logger()

# 进度提示直接写 stderr——TUI 启动阶段 logging 只落 debug.log,
# 用户在终端里看不到进度,20s+ 静默容易误判为卡死。
def _console(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)

# CSV 相对 configs 目录的名字(与 ConfigStore conf_name 同一坐标系,无后缀)。
ENTRIES_CONF_NAME = "hearing/reaction_entries"


def load_entries_csv(path: str | Path) -> list[tuple[str, str]]:
    """读标注 CSV(user_text,fine_code,bucket_code)→ [(text, bucket_code)]。"""
    entries: list[tuple[str, str]] = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            text = (row.get("user_text") or "").strip()
            code = (row.get("bucket_code") or "").strip()
            if text and code:
                entries.append((text, code))
    return entries


class StellaClassifier(ReactionClassifier):
    def __init__(
        self,
        configs: ConfigStore,
        *,
        entries: list[tuple[str, str]] | None = None,
        threshold: float | None = None,
    ):
        """Stella embedding 匹配分类器。__init__ 只记录配置,不加载模型。

        :param configs: ConfigStore,读取 ReactionClassifierConfig(总开关)与
            StellaClassifierConfig(model_name/threshold/device/timeout);
            也用于解析 CSV 的 workspace configs 路径(不用 Path(__file__) 拼)。
        :param entries: 可选的条目覆盖 [(text, bucket_code)],eval 注入 80% 训练
            子集用(held-out 绝不进匹配库);不传则 warmup 加载全量 CSV。
        :param threshold: 可选的阈值覆盖,扫阈模式用;不传则用 config。
        """
        self._enabled = configs.get(ReactionClassifierConfig).enabled
        conf = configs.get(StellaClassifierConfig)
        self._model_name = conf.model_name
        self._threshold = threshold if threshold is not None else conf.threshold
        self._device = conf.device
        self._timeout = conf.timeout
        # get_config_path 给的是 <configs>/<name>.yml,换后缀得 CSV 的绝对路径
        self._csv_path = Path(
            configs.get_config_path(ENTRIES_CONF_NAME)
        ).with_suffix(".csv")
        self._entries_override = entries
        # 生产 ghost 进程的默认 executor 被 topic 回调 / zenoh publish 高频共用
        # (wheel topic/window.py、zenoh_topics.py 都 run_in_executor(None, ...)),
        # 排队等待会吃光 0.8s 硬超时预算(2026-07-30 实测:warmup 62.7s、classify
        # 全量超时,standalone 却 7s/50ms)。专用单线程池隔离,顺带串行化 encode。
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stella")
        self._model = None
        self._entry_texts: list[str] = []
        self._entry_codes: list[str] = []
        self._entry_vecs = None  # (N, dim) 归一化矩阵
        self._warned_extra_codes = False

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def threshold(self) -> float:
        return self._threshold

    @threshold.setter
    def threshold(self, value: float) -> None:
        """扫阈模式复用同一实例(模型/条目矩阵不重载),只改判定阈值。"""
        self._threshold = value

    async def warmup(self) -> None:
        """加载 SentenceTransformer + 全量编码条目为归一化向量矩阵。

        同步阻塞(在 __aenter__ 阶段调用,事件循环尚未进入稳态);
        失败只 warning + 置 disabled,不抛——绝不让 HearingNucleus 起不来。
        """
        if not self._enabled:
            return
        try:
            t0 = time.monotonic()
            _console("\n→ MOSS is booting — loading models and warming up nuclei.")
            _console(
                "  First launch may download models (~400MB); "
                "subsequent launches use local cache."
            )
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(self._executor, self._load, t0)
            elapsed = time.monotonic() - t0
            _console(
                f"→ Stella classifier ready "
                f"(model={self._model_name}, entries={len(self._entry_codes)}, "
                f"device={self._device}, threshold={self._threshold:.2f}, "
                f"total={elapsed:.1f}s)"
            )
            _log.info(
                "Stella 分类器就绪: model=%s entries=%d device=%s threshold=%.2f 加载耗时=%.1fs",
                self._model_name,
                len(self._entry_codes),
                self._device,
                self._threshold,
                elapsed,
            )
        except Exception:
            self._enabled = False
            _log.warning(
                "Stella 分类器 warmup 失败,已禁用(classify 恒回退中性兜底)。"
                "model=%s csv=%s。检查: 首次加载需从 Hugging Face 下载 ~400MB,"
                "国内网络可设 HF_ENDPOINT=https://hf-mirror.com;"
                "CSV 是否存在且格式为 user_text,fine_code,bucket_code",
                self._model_name,
                self._csv_path,
                exc_info=True,
            )

    def _load(self, t_submit: float) -> None:
        t_start = time.monotonic()
        import logging
        import torch
        from sentence_transformers import SentenceTransformer

        # 忙进程里 torch 多线程 intra-op 与事件循环/音频线程互相踩踏
        # (oversubscription),单句编码反而更慢。单线程 BERT-base 单句几十 ms 足够。
        torch.set_num_threads(1)

        if self._entries_override is not None:
            entries = self._entries_override
        else:
            entries = load_entries_csv(self._csv_path)
        if not entries:
            raise ValueError(f"reaction_entries 为空: {self._csv_path}")

        n_entries = len(entries)

        # SentenceTransformer 加载时 transformers 会打两类无害 WARNING:
        # (1) BERT pooler.dense 未被预训练——stella 用 mean pooling 不走 pooler;
        # (2) layers not sharded——单机 CPU 部署,不适用分布式分片逻辑。
        # 抑制掉避免干扰终端的进度输出。
        for _name in ("transformers", "sentence_transformers"):
            _l = logging.getLogger(_name)
            _l.setLevel(logging.ERROR)

        # 缓存优先:被墙网络下 HF hub 联网检查每个文件重试可达分钟级,模型已
        # 缓存时绝不能碰网。仅本地缺缓存(首次部署)才放开联网下载。
        try:
            self._model = SentenceTransformer(
                self._model_name, device=self._device, local_files_only=True
            )
        except Exception:
            _log.info(
                "Stella 本地缓存未命中,转联网下载: model=%s", self._model_name
            )
            _console(
                "→ Downloading Stella model from HuggingFace (~400MB), "
                "please wait…"
            )
            self._model = SentenceTransformer(self._model_name, device=self._device)
            _console("→ Download complete.")
        t_model = time.monotonic()
        _console(f"→ Encoding {n_entries} reaction entries with Stella…")
        self._entry_texts = [t for t, _ in entries]
        self._entry_codes = [c for _, c in entries]
        self._entry_vecs = self._model.encode(
            self._entry_texts, normalize_embeddings=True
        )
        t_entries = time.monotonic()
        # torch 首次单句推理有懒初始化开销(实机首句 1198ms,离 1.2s 硬超时仅 2ms),
        # 用 dummy 单句编码在 warmup 里吃掉,首个真实 turn 直接进稳态延迟。
        self._model.encode(["预热"], normalize_embeddings=True)
        _log.info(
            "Stella _load 分段耗时: 排队 %.1fs 模型加载 %.1fs 条目编码 %.1fs 首句预热 %.1fs",
            t_start - t_submit,
            t_model - t_start,
            t_entries - t_model,
            time.monotonic() - t_entries,
        )

    async def classify(self, text: str, buckets: dict) -> str | None:
        if not self._enabled or not buckets:
            return None
        if self._entry_vecs is None:
            # warmup 未完成(仍在加载)或已失败:HearingNucleus 在 __aenter__ 中
            # 先置 running 再 await warmup,期间到达的 turn 会走到这里。
            _log.warning(
                "Stella classify 跳过: warmup 尚未完成, 回退中性兜底. text=%r",
                (text or "")[:30],
            )
            return None
        try:
            t0 = time.monotonic()
            loop = asyncio.get_running_loop()
            code, compute_ms = await asyncio.wait_for(
                loop.run_in_executor(self._executor, self._match, text, buckets),
                timeout=self._timeout,
            )
            total_ms = (time.monotonic() - t0) * 1000
            _log.info(
                "Stella 分类: %r -> %s (总 %.0fms, 计算 %.0fms, 排队 %.0fms)",
                (text or "")[:30],
                code,
                total_ms,
                compute_ms,
                total_ms - compute_ms,
            )
            return code
        except Exception:
            _log.warning(
                "Stella classify 失败(timeout=%.1fs), 回退中性兜底",
                self._timeout,
                exc_info=True,
            )
            return None

    def _match(self, text: str, buckets: dict) -> tuple[str | None, float]:
        """同步匹配——必须在 stella 专用线程里跑。返回 (code, 计算耗时ms)。

        条目级 cosine → 「CSV code ∩ buckets 键」上桶内 max-pooling →
        阈值判断。buckets 的 desc/egs 不参与计算,键集合只作候选集过滤,
        保证返回值必是 buckets 的键之一(上游查表永不 KeyError)。
        """
        t_start = time.monotonic()
        user_vec = self._model.encode([text or ""], normalize_embeddings=True)[0]
        scores = self._entry_vecs @ user_vec  # 归一化向量,点积即 cosine

        bucket_scores: dict[str, float] = {}
        extra_codes = set()
        for code, score in zip(self._entry_codes, scores):
            if code not in buckets:
                extra_codes.add(code)
                continue
            if score > bucket_scores.get(code, float("-inf")):
                bucket_scores[code] = float(score)

        if extra_codes and not self._warned_extra_codes:
            self._warned_extra_codes = True
            _log.warning(
                "reaction_entries.csv 含不在当前 buckets 的 code %s,已忽略不参与竞争"
                "(桶定义改了记得同步 CSV): %s",
                sorted(extra_codes),
                self._csv_path,
            )
        if not bucket_scores:
            return None, (time.monotonic() - t_start) * 1000

        best_code = max(bucket_scores, key=bucket_scores.get)
        best_score = bucket_scores[best_code]
        if best_score < self._threshold:
            _log.info(
                "stella low-confidence fallback: text=%r best_code=%s best_score=%.3f threshold=%.2f",
                (text or "")[:30],
                best_code,
                best_score,
                self._threshold,
            )
            return None, (time.monotonic() - t_start) * 1000
        return best_code, (time.monotonic() - t_start) * 1000
