# IoC Provider 声明 — 声明"这个接口由这个工厂生产"。
# 在此文件中定义 Provider 实例，Matrix 启动时自动发现并注入 IoC 容器。
from MOSS.manifests.providers import *
# ReachyMini 硬件对象由 channel.py 的 _bootstrap_reachy_mini 直接构造，
# 不再通过 IoC Provider 注入。
