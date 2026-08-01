"""main.py 多源编排逻辑测试: primary_source 配置 + 动态源上下线切换。"""
from __future__ import annotations

import pytest

from main import compute_nondeliberate_map


class TestComputeNondeliberateMap:
    """compute_nondeliberate_map 纯函数——覆盖配置生效 + 动态切换场景。"""

    def test_single_source_no_force(self):
        """单源时无论 primary_source 配什么,自己都是主源,不强制 nondeliberate。"""
        for primary in ("reachy_mini", "mac"):
            result = compute_nondeliberate_map(
                active_sources={"mac"},
                primary_source=primary,
            )
            assert result == {"mac": False}

    def test_multi_default_primary_reachy_mini(self):
        """双源并存 + primary_source=reachy_mini → mac 强制 nondeliberate。"""
        result = compute_nondeliberate_map(
            active_sources={"mac", "reachy_mini"},
            primary_source="reachy_mini",
        )
        assert result == {"reachy_mini": False, "mac": True}

    def test_multi_primary_mac(self):
        """双源并存 + primary_source=mac → reachy_mini 强制 nondeliberate。"""
        result = compute_nondeliberate_map(
            active_sources={"mac", "reachy_mini"},
            primary_source="mac",
        )
        assert result == {"reachy_mini": True, "mac": False}

    def test_primary_not_in_active_all_deliberate(self):
        """primary_source 指向不在线的源时,所有活跃源都是 deliberate。"""
        result = compute_nondeliberate_map(
            active_sources={"mac"},
            primary_source="reachy_mini",
        )
        assert result == {"mac": False}

    # -- 动态切换场景 --

    def test_dynamic_mac_first_then_reachy_joins(self):
        """模拟: 启动时只有 mac → reachy_mini 中途上线 → 主源切换。"""
        # 初始: 只有 mac 在线
        state = compute_nondeliberate_map(
            active_sources={"mac"},
            primary_source="reachy_mini",
        )
        assert state == {"mac": False}, "单 mac 时自身为主源"

        # reachy_mini 上线: 双源并存
        state = compute_nondeliberate_map(
            active_sources={"mac", "reachy_mini"},
            primary_source="reachy_mini",
        )
        assert state == {"reachy_mini": False, "mac": True}, (
            "reachy_mini 上线后成为主源,mac 降为 ambient"
        )

    def test_dynamic_reachy_first_then_mac_joins(self):
        """模拟: 启动时只有 reachy_mini → mac 中途上线 → reachy_mini 保持主源。"""
        # 初始: 只有 reachy_mini 在线
        state = compute_nondeliberate_map(
            active_sources={"reachy_mini"},
            primary_source="reachy_mini",
        )
        assert state == {"reachy_mini": False}

        # mac 上线: 双源并存,reachy_mini 仍是主源
        state = compute_nondeliberate_map(
            active_sources={"mac", "reachy_mini"},
            primary_source="reachy_mini",
        )
        assert state == {"reachy_mini": False, "mac": True}

    def test_dynamic_both_online_then_reachy_goes_offline(self):
        """模拟: 双源在线 → reachy_mini 下线 → mac 恢复为主源。"""
        # 双源在线
        state = compute_nondeliberate_map(
            active_sources={"mac", "reachy_mini"},
            primary_source="reachy_mini",
        )
        assert state == {"reachy_mini": False, "mac": True}

        # reachy_mini 下线
        state = compute_nondeliberate_map(
            active_sources={"mac"},
            primary_source="reachy_mini",
        )
        assert state == {"mac": False}, "reachy_mini 下线后 mac 恢复为主源"

    def test_dynamic_both_online_then_mac_goes_offline(self):
        """模拟: 双源在线 → mac 下线 → 只剩 reachy_mini。"""
        # 双源在线
        state = compute_nondeliberate_map(
            active_sources={"mac", "reachy_mini"},
            primary_source="reachy_mini",
        )
        assert state == {"reachy_mini": False, "mac": True}

        # mac 下线
        state = compute_nondeliberate_map(
            active_sources={"reachy_mini"},
            primary_source="reachy_mini",
        )
        assert state == {"reachy_mini": False}

    def test_dynamic_primary_switch_at_runtime(self):
        """模拟: 运行时改配置切换主源 (mac ↔ reachy_mini)。"""
        # 双源在线,主源 reachy_mini
        state = compute_nondeliberate_map(
            active_sources={"mac", "reachy_mini"},
            primary_source="reachy_mini",
        )
        assert state == {"reachy_mini": False, "mac": True}

        # 用户改了 yml: primary_source → mac (重启 listener 后生效)
        state = compute_nondeliberate_map(
            active_sources={"mac", "reachy_mini"},
            primary_source="mac",
        )
        assert state == {"reachy_mini": True, "mac": False}
