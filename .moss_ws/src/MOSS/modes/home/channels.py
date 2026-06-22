# Home mode — 只连接 Reachy Mini 本体，不导入 jetarm/xgo。
# 家庭场景不需要机械臂和机器狗。

from MOSS.manifests.channels import *
from moss_in_reachy_mini.channel import reachy_mini_chan

main.import_channels(reachy_mini_chan)

# -- video recorder (挂载到 main，不依赖 reachy_mini_chan 启动状态) --
def _bootstrap_video_recorder(channel, container):
    from moss_in_reachy_mini.video.recorder_channel import VideoRecorder
    from moss_in_reachy_mini.video.recorder_worker import VideoRecorderWorker
    worker = container.force_fetch(VideoRecorderWorker)
    vr = VideoRecorder(worker)
    channel.import_channels(vr.as_channel())

main.on_bootstrap(_bootstrap_video_recorder)