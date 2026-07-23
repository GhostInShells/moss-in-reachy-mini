from MOSS.manifests.channels import *
from ghoshell_moss.bridges.zmq_channel import ZMQChannelProxy

# 铁头机械臂连接点
main.import_channels(ZMQChannelProxy(
    name="jetarm",
    address="tcp://192.168.1.14:9527",
))
