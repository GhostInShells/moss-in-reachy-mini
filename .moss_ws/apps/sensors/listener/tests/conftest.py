import sys
from pathlib import Path

from ghoshell_moss.contracts import LocalWorkspace
from ghoshell_moss.contracts.configs import ConfigStore, YamlConfigStore
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def listener_configs() -> ConfigStore:
    """listener app 自管 configs/ 的真 ConfigStore。

    asr_hotwords.yml / listener.yml / funasr.yml 都在 listener app configs/ 下,
    走 cell_workspace 风格读取(见 main.py 的 cfg_store)。
    """
    ws = LocalWorkspace(str(Path(__file__).resolve().parent.parent))
    return YamlConfigStore(ws.configs())
