from MOSS.manifests.channels import *
from moss_in_reachy_mini.channel import reachy_mini_chan
from ghoshell_moss.bridges.zmq_channel import ZMQChannelProxy

main.import_channels(reachy_mini_chan)
# 清寒机械狗连接点
main.import_channels(ZMQChannelProxy(
    name="xgo",
    address="tcp://192.168.3.146:9528",
))
