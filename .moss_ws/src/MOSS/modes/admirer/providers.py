from MOSS.manifests.providers import *

# ReachyMini 硬件对象由 channel.py 的 _bootstrap_reachy_mini 直接构造，
# 不再通过 IoC Provider 注入。
