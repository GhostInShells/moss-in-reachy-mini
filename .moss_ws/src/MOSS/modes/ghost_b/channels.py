import os
from MOSS.manifests.channels import *
from moss_in_reachy_mini.favorability import favorability_chan
from moss_in_reachy_mini.chatroom_reply import chatroom_reply_chan

extra_channels = [favorability_chan, chatroom_reply_chan]

if os.environ.get("MOSS_REACHY_MINI_ENABLED", "1") != "0":
    from moss_in_reachy_mini.channel import reachy_mini_chan
    extra_channels.append(reachy_mini_chan)

main.import_channels(*extra_channels)
