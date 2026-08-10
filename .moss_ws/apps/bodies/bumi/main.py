"""Bumi body app — Bumi 人形机器人躯体控制(失能调试优先,按需使能)。

提供根 channel `bumi`:
- 遥测命令 health/mode/joints/imu/battery(任何状态可用,只读)
- 默认状态 disabled(失能遥测态),动作命令按需后续加入

SDK 优雅降级: 算力板外(如 Mac 开发)无 highcontrol_py 时 app 照常启动,
遥测返回空哨兵 — F2 音频与 MOSS 集成可不依赖真机开发。
"""

import logging

from ghoshell_common.contracts import LoggerItf
from ghoshell_moss.core.blueprint.matrix import Matrix

from moss import BumiController
from sdk import BumiSdkClient


async def main(matrix: Matrix) -> None:
    container = matrix.container
    log = container.force_fetch(LoggerItf) or logging.getLogger("bumi")

    sdk = BumiSdkClient(logger=log)
    controller = BumiController(sdk, logger=log)
    channel = controller.as_channel()

    await matrix.provide_channel(channel)


if __name__ == "__main__":
    Matrix.discover().run(main)
