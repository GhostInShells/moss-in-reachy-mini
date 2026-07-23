"""Vision infer app 共享 fixtures。"""

import logging
import tempfile
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def test_logger() -> logging.Logger:
    return logging.getLogger("vision_infer_test")


@pytest.fixture
def temp_storage_dir() -> str:
    with tempfile.TemporaryDirectory() as d:
        yield d


def make_embedding(seed: float = 0.0) -> "np.ndarray":
    """生成一个 L2 归一化的 512d embedding（确定性）。"""
    s = int(abs(seed) * 10000) + 42
    rng = np.random.RandomState(s)
    emb = rng.randn(512).astype(np.float32)
    return emb / np.linalg.norm(emb)
