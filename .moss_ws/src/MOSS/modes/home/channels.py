# Home mode — 只连接 Reachy Mini 本体，不导入 jetarm/xgo。
# 家庭场景不需要机械臂和机器狗。

from MOSS.manifests.channels import *
from moss_in_reachy_mini.channel import reachy_mini_chan

main.import_channels(reachy_mini_chan)