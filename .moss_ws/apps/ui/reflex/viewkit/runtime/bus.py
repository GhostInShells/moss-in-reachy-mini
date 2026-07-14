"""进程内事件总线 —— 外部系统与 Reflex UI 共用的事件队列。

moss_in_reflex.moss_listener 是唯一消费者；生产者有两类：
- event_generator 生成的 channel 命令（AI 驱动）
- layout 内的用户交互 handler（用户驱动）

用户交互也统一走队列而不是直接改 State，是为了让 LayoutSnapshot
在同一条路径上更新——AI 通过 context_messages 看到的注意力状态
（focus / aux）才能和用户实际操作保持一致。

放在独立模块是为了避免 layout ← → 应用入口的循环导入。
"""

import asyncio

from viewkit.events import EventModel

QUEUE: asyncio.Queue[EventModel] = asyncio.Queue()
