"""Bumi SDK 客户端封装。

把 Noetix 的 `highcontrol_py`(pybind,只在算力板 Jetson aarch64 上可用)包一层:

- **优雅降级**: 算力板上 import 不到 SDK 时,`connected=False`,所有读返回空哨兵,
  保证 app 在 Mac 上也能启动/开发(F2 音频、MOSS 集成不依赖真机)。
- **mock 模式**: `mock=True` 返回合成遥测,供 `test_channel` 冒烟测试用。
- **安全种子**: `publish_cmd` 内置 ≥2ms 间隔限速(安全红线 #2),所有动作命令以后都必须走它。

> ⚠️ pybind 签名未定: 厂商 Python 示例 `publish_cmd(0, 0, ControlCmd.STARTTEACH, 0)` 只有 4 参,
> 与 C++ 5 参签名对不上。真机上实测确认后校准(见 FEATURE.md Implementation Notes)。
> 关节 pos/弧度/正负号方向也以真机遥测实测为准,不信文档。
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

WORKMODE_NAMES: dict[int, str] = {
    0: "使能",
    1: "准备",
    2: "走路",
    5: "舞蹈",
    8: "打招呼",
    9: "握手",
    10: "欢呼",
    11: "开始示教",
    23: "播放示教",
    26: "保护模式",
    27: "倒地起身",
    28: "起身倒地",
    30: "失能",
    31: "舞蹈1",
    32: "舞蹈2",
    33: "擦眼泪",
}

# HighController 动作类 ControlCmd 枚举(阶段 2 起用)
ControlCmd = {
    "WALK": "WALK",
    "SWING": "SWING",
    "SHAKE": "SHAKE",
    "CHEER": "CHEER",
    "RUN": "RUN",
    "START": "START",
    "SWITCH": "SWITCH",
    "STARTTEACH": "STARTTEACH",
    "SAVETEACH": "SAVETEACH",
    "PLAYTEACH": "PLAYTEACH",
    "DANCE": "DANCE",
    "DANCE1": "DANCE1",
    "DANCE2": "DANCE2",
    "FALLTOSTAND": "FALLTOSTAND",
    "STANDTOFALL": "STANDTOFALL",
    "TEAR": "TEAR",
    "DEFAULT": "DEFAULT",
}


def mode_name(mode: int | None) -> str:
    if mode is None:
        return "未知(SDK 未连接)"
    return WORKMODE_NAMES.get(mode, f"未知({mode})")


class BumiSdkClient:
    """Bumi HighController 客户端 — 遥测接口 + 限速 publish_cmd 的薄封装。"""

    # 安全红线 #2: publish_cmd 两次调用间隔 ≥2ms
    _PUBLISH_MIN_INTERVAL_S = 0.002

    def __init__(self, mock: bool = False, logger: logging.Logger | None = None):
        self.logger = logger or logging.getLogger("bumi.sdk")
        self._mock = mock
        self._hc = None
        self._connected = False
        self._sdk_error: str | None = None
        self._publish_lock = threading.Lock()
        self._last_publish_ts = 0.0

        if mock:
            self._connected = True
            return

        try:
            import highcontrol_py as hc  # type: ignore  # 仅算力板存在

            self._hc = hc
            self._hc.init()
            self._connected = True
            self.logger.info("highcontrol_py 已连接")
        except Exception as e:
            self._connected = False
            self._sdk_error = str(e)
            self.logger.warning("highcontrol_py 不可用(app 仍可启动,遥测返回空): %s", e)

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def sdk_error(self) -> str | None:
        return self._sdk_error

    # -- 遥测(只读,失能态安全) ---------------------------------------------

    def mode(self) -> int | None:
        """当前 workmode 值。失能=30,保护=26。"""
        if self._mock:
            return 30
        if not self._connected:
            return None
        try:
            return int(self._hc.get_mode())
        except Exception as e:
            self.logger.debug("get_mode 失败: %s", e)
            return None

    def joint_state(self) -> list[dict[str, Any]] | None:
        """21 关节状态列表。形状未定,防御性归一化;形状对不上时返回 None。"""
        if self._mock:
            return [
                {"id": i, "pos": round(0.01 * i, 4), "vel": 0.0, "effort": 0.0}
                for i in range(21)
            ]
        if not self._connected:
            return None
        try:
            raw = self._hc.get_joint_state()
        except Exception as e:
            self.logger.debug("get_joint_state 失败: %s", e)
            return None
        return self._normalize_joints(raw)

    def imu(self) -> dict[str, Any] | None:
        """IMU 数据(方向/角速度/加速度等,字段以真机为准)。"""
        if self._mock:
            return {"roll": 0.0, "pitch": 0.0, "yaw": 0.0, "accel": [0.0, 0.0, 9.8]}
        if not self._connected:
            return None
        try:
            raw = self._hc.get_imu_data()
            return self._as_dict(raw)
        except Exception as e:
            self.logger.debug("get_imu_data 失败: %s", e)
            return None

    def bms(self) -> dict[str, Any] | None:
        """电池 BMS 数据(电压/电量/温度等)。"""
        if self._mock:
            return {"voltage": 48.0, "soc": 0.8, "temperature": 30.0}
        if not self._connected:
            return None
        try:
            raw = self._hc.get_robot_bms_data()
            return self._as_dict(raw)
        except Exception as e:
            self.logger.debug("get_robot_bms_data 失败: %s", e)
            return None

    # -- 动作(阶段 2 起暴露;现在只留安全原语) --------------------------------

    def publish_cmd(self, x: float, y: float, z: float, action: str, index: int = 0) -> None:
        """发送 HighController 动作指令。

        安全约束(写死在这里,任何动作命令都绕不开):
        - 边沿触发: 动作指令只发一次,之后由调用方持续发 DEFAULT(阶段 2 封装)。
        - ≥2ms 间隔: 内部限速,调用太快会被本方法拉齐。
        - x/y/z 归一化 [-1,1],仅 WALK 等模式生效。
        """
        if not self._connected:
            self.logger.warning("publish_cmd 被忽略: SDK 未连接 (action=%s)", action)
            return
        with self._publish_lock:
            now = time.monotonic()
            gap = now - self._last_publish_ts
            if gap < self._PUBLISH_MIN_INTERVAL_S:
                time.sleep(self._PUBLISH_MIN_INTERVAL_S - gap)
            self._hc.publish_cmd(x, y, z, action, index)
            self._last_publish_ts = time.monotonic()

    # -- 内部工具 -----------------------------------------------------------

    @staticmethod
    def _normalize_joints(raw: Any) -> list[dict[str, Any]] | None:
        """把 get_joint_state 的返回值归一到 [ {id,pos,vel,effort}, ... ]。

        返回结构未定:可能是 list/tuple/np array/对象列表。防御性转换,
        认不出形状就返回 None(上层显示"未校准")。
        """
        try:
            if isinstance(raw, dict):
                # 可能是 {id: pos} 或 {pos:[...], vel:[...]} 等
                if "pos" in raw:
                    pos = list(raw["pos"])
                    vel = list(raw.get("vel", [None] * len(pos)))
                    eff = list(raw.get("effort", [None] * len(pos)))
                    return [
                        {"id": i, "pos": pos[i], "vel": vel[i], "effort": eff[i]}
                        for i in range(len(pos))
                    ]
                # 认不出结构的 dict:按 key 顺序包一层 raw
                return [{"key": k, "value": v} for k, v in raw.items()]
            seq = list(raw)
            rows = []
            for i, item in enumerate(seq):
                if isinstance(item, dict):
                    row = dict(item)
                    row.setdefault("id", i)
                    rows.append(row)
                else:
                    rows.append({"id": i, "pos": item})
            return rows
        except Exception:
            return None

    @staticmethod
    def _as_dict(raw: Any) -> dict[str, Any]:
        """把 SDK 返回对象转 dict;已知有 __dict__ 的对象解包,否则原样包一层。"""
        if isinstance(raw, dict):
            return raw
        if hasattr(raw, "__dict__"):
            return dict(raw.__dict__)
        return {"raw": str(raw)}
