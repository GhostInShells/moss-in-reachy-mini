# Default mode 的 main channel — 从零构建标准 shell main channel。
# 如需复用全局 main，改为 from MOSS.manifests.channels import main。

from MOSS.manifests.channels import main
from moss_in_reachy_mini.channel import reachy_mini_chan

main.import_channels(reachy_mini_chan)

# -- video recorder (轻量，绕过 reachy_mini_chan 的 vision/body 初始化) --
def _bootstrap_video_recorder(channel, container):
    from moss_in_reachy_mini.video.recorder_channel import VideoRecorder
    from moss_in_reachy_mini.video.recorder_worker import VideoRecorderWorker
    worker = container.force_fetch(VideoRecorderWorker)
    vr = VideoRecorder(worker)
    channel.import_channels(vr.as_channel())

main.on_bootstrap(_bootstrap_video_recorder)

