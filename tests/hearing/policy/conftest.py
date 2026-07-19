"""policy 测试的真链路夹具:真 ConfigStore 读真 configs/hearing/*.yml。

守卫用例直接校验随仓库发布的打磨数据本身(词池安全/情感软档等),所以夹具
指向工作区实盘 yml,而非造 mock 数据——mock 过的池测过也白测。
"""
from __future__ import annotations

from pathlib import Path

import pytest
from ghoshell_moss.contracts import LocalWorkspace
from ghoshell_moss.contracts.configs import ConfigStore, YamlConfigStore

# tests/hearing/policy/conftest.py → 上溯 3 层到仓库根。
_REPO_ROOT = Path(__file__).resolve().parents[3]
_MOSS_WS = _REPO_ROOT / ".moss_ws"


@pytest.fixture
def configs() -> ConfigStore:
    """真 ConfigStore,根挂工作区 configs/,读实盘 hearing/*.yml。"""
    ws = LocalWorkspace(str(_MOSS_WS))
    return YamlConfigStore(ws.configs())
