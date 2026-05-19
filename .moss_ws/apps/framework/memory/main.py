from ghoshell_common.contracts.storage import MemoryStorage
from ghoshell_moss.contracts import Workspace
from ghoshell_moss.core.blueprint.matrix import Matrix

from framework.apps.memory.storage_memory import StorageMemory


async def provide_memory(matrix: Matrix):
    # ws = matrix.container.force_fetch(Workspace)
    m = StorageMemory(MemoryStorage(dir_="memory"))

    await matrix.provide_channel(m.as_channel())


if __name__ == "__main__":
    # 使用 Matrix 启动，会自动处理 Host 环境发现
    try:
        Matrix.discover().run(provide_memory)
    except KeyboardInterrupt:
        print("\n[Watcher] 用户手动终止测试。")
    except Exception as e:
        print(f"\n[Watcher] 异常退出: {e}")
