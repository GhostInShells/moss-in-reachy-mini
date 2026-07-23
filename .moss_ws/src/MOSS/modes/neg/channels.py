from MOSS.manifests.channels import *
from ghoshell_moss.bridges.zmq_channel import ZMQChannelProxy

# 清寒机械狗连接点
main.import_channels(ZMQChannelProxy(
    name="xgo",
    address="tcp://192.168.3.146:9528",
))
