"""Face enrollment channel — 暴露原子人脸录入命令给 Ghost。

所有命令都是无状态的原子操作。录入流程（顺序、重试、引导语）由 Ghost prompt 编排。
"""

from ghoshell_moss import new_channel
from ghoshell_moss.core import CommandUtil
from ghoshell_moss.core.concepts.command import CommandTaskResult

from moss_in_reachy_mini.face_enrollment.service import FaceEnrollmentService

face_enrollment_chan = new_channel(
    name="face_enrollment",
    description="人脸录入：采集多角度人脸图像、训练识别模型、验证识别结果",
)


@face_enrollment_chan.build.command(blocking=True)
async def capture_frame(name: str, pose: str) -> CommandTaskResult:
    """采集一帧人脸图像。调用前先语音引导用户摆好姿势。

    :param name: 用户名
    :param pose: 姿态：front（正面）、left（左侧）、right（右侧）
    """
    service = CommandUtil.get_contract(FaceEnrollmentService)
    success = await service.capture_frame(name, pose)
    if success:
        return CommandTaskResult(result=f"已采集 {name} 的 {pose} 图像")
    return CommandTaskResult(result=f"采集失败：未检测到人脸，请确认用户面部在摄像头视野中")


@face_enrollment_chan.build.command(blocking=True)
async def train(name: str) -> CommandTaskResult:
    """用已采集的图像训练人脸模型。必须在采集完所有角度后调用。

    :param name: 用户名
    """
    service = CommandUtil.get_contract(FaceEnrollmentService)
    success = service.train(name)
    if success:
        return CommandTaskResult(result=f"{name} 的人脸模型训练完成")
    return CommandTaskResult(result=f"训练失败：没有找到 {name} 的有效人脸图像")


@face_enrollment_chan.build.command(blocking=True)
async def verify(name: str) -> CommandTaskResult:
    """验证能否在摄像头中识别出指定用户。训练后调用以确认录入成功。

    :param name: 用户名
    """
    service = CommandUtil.get_contract(FaceEnrollmentService)
    recognized = await service.verify(name)
    if recognized:
        return CommandTaskResult(result=f"验证成功，已能识别 {name}")
    return CommandTaskResult(result=f"验证失败，未能识别 {name}")


@face_enrollment_chan.build.command(blocking=True)
async def cancel_enrollment(name: str) -> CommandTaskResult:
    """取消录入，清理已采集但未完成训练的图像数据。

    :param name: 用户名
    """
    service = CommandUtil.get_contract(FaceEnrollmentService)
    service.clear_enrollment(name)
    return CommandTaskResult(result=f"已清理 {name} 的录入数据")
