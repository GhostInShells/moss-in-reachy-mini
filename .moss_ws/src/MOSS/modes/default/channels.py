# Default mode 的 main channel — 从零构建标准 shell main channel。
# 如需复用全局 main，改为 from MOSS.manifests.channels import main。

from MOSS.manifests.channels import main
from moss_in_reachy_mini.channel import reachy_mini_chan

main.import_channels(reachy_mini_chan)

