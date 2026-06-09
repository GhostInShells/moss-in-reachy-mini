import asyncio
import logging
import os
import sys

# import cv2
import numpy as np
from PIL import Image
# from picamera2 import Picamera2

from ghoshell_moss import PyChannel, Message, Text, Base64Image
from ghoshell_moss.core.concepts.command import CommandTaskResult

#引入 /home/pi/RaspberryPi-CM5/xgovenv/lib/python3.11/site-packages
sys.path.insert(0, "/home/pi/RaspberryPi-CM5/xgovenv/lib/python3.11/site-packages")

from xgolib import XGO, XGOorder

logger = logging.getLogger(__name__)

# 日志写入文件，方便调试时查看
_log_file = os.path.join(os.path.dirname(__file__), "xgo_debug.log")
_fh = logging.FileHandler(_log_file, mode="w", encoding="utf-8")
_fh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
_fh.setLevel(logging.DEBUG)
logger.addHandler(_fh)
logger.setLevel(logging.DEBUG)

COLOR_RANGES = {
    "red":    (np.array([0, 70, 72]),   np.array([7, 255, 255])),
    "green":  (np.array([54, 109, 78]), np.array([77, 255, 255])),
    "blue":   (np.array([100, 150, 100]), np.array([120, 255, 255])),
    "yellow": (np.array([26, 100, 91]), np.array([32, 255, 255])),
}


class _PID:
    """简易位置式 PID，用于颜色追踪时的水平纠偏。"""

    def __init__(self, kp=0.25, ki=0.0, kd=0.0001):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self._prev_error = 0
        self._integral = 0

    def compute(self, current, target):
        error = target - current
        self._integral += error
        derivative = error - self._prev_error
        self._prev_error = error
        return self.kp * error + self.ki * self._integral + self.kd * derivative


DOG_ACTIONS = {
    "get_down":       {"id": 1,   "duration": 3,  "cn": "趴下"},
    "stand_up":       {"id": 2,   "duration": 3,  "cn": "站起"},
    "crawl":          {"id": 3,   "duration": 5,  "cn": "匍匐前进"},
    "turn_around":    {"id": 4,   "duration": 5,  "cn": "转圈"},
    "squat":          {"id": 6,   "duration": 4,  "cn": "蹲起"},
    "3_axis":         {"id": 10,  "duration": 7,  "cn": "三轴转动"},
    "pee":            {"id": 11,  "duration": 7,  "cn": "撒尿"},
    "sit_down":       {"id": 12,  "duration": 5,  "cn": "坐下"},
    "wave_hand":      {"id": 13,  "duration": 7,  "cn": "招手"},
    "stretch":        {"id": 14,  "duration": 10, "cn": "伸懒腰"},
    "wave_body":      {"id": 15,  "duration": 6,  "cn": "波浪运动"},
    "swing":          {"id": 16,  "duration": 6,  "cn": "摇摆运动"},
    "handshake":      {"id": 19,  "duration": 10, "cn": "握手"},
    "show_arm":       {"id": 20,  "duration": 9,  "cn": "展示机械臂"},
    "push_up":        {"id": 21,  "duration": 8,  "cn": "俯卧撑"},
    "dance":          {"id": 23,  "duration": 6,  "cn": "跳舞"},
    "arm_up":         {"id": 128, "duration": 10, "cn": "机械臂上抓"},
    "arm_mid":        {"id": 129, "duration": 10, "cn": "机械臂中抓"},
    "arm_down":       {"id": 130, "duration": 10, "cn": "机械臂下抓"},
    "climb_stairs":   {"id": 144, "duration": 12, "cn": "上楼梯"},
}


class XgoChannel:

    def __init__(self, xgo: XGO):
        self.xgo = xgo

    def _capture_frame(self):
        """Capture a single frame from the camera and return as PIL Image (RGB)."""
        frame = self._capture_cv_frame()
        if frame is not None:
            return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        return None

    async def reset(self):
        """
        机器狗停止运动，所有参数恢复到初始状态
        The robot dog stops moving and all parameters return to the initial state
        """
        self.xgo.stop()

    async def move(self, action: str, duration: int):
        """
        机器狗根据动作类型和持续时间执行移动

        :param action: 动作类型，支持: forward/back/left/right/turnleft/turnright
        :param duration: 持续时间, 单位为秒
        """
        action = action.lower()
        if action in ["forward", "前进"]:
            self.xgo.move_x(step=20, runtime=0)
            await asyncio.sleep(duration)
            self.xgo.stop()
        elif action in ["back", "后退"]:
            self.xgo.move_x(step=-20, runtime=0)
            await asyncio.sleep(duration)
            self.xgo.stop()
        elif action in ["left", "向左"]:
            self.xgo.move_y(step=12, runtime=0)
            await asyncio.sleep(duration)
            self.xgo.stop()
        elif action in ["right", "向右"]:
            self.xgo.move_y(step=-12, runtime=0)
            await asyncio.sleep(duration)
            self.xgo.stop()
        elif action in ["turnleft", "left_turn", "leftturn", "左转"]:
            self.xgo.turn(step=1, runtime=0)
            await asyncio.sleep(duration)
            self.xgo.stop()
        elif action in ["turnright", "right_turn", "rightturn", "右转"]:
            self.xgo.turn(step=-1, runtime=0)
            await asyncio.sleep(duration)
            self.xgo.stop()
        else:
            raise ValueError(f"Unsupported action: {action}")

    async def action(self, action_name: str):
        """
        机器狗根据动作名称执行动作

        :param action_name: 动作名称(英文)，支持的动作如下:
            get_down, stand_up, crawl, turn_around, squat, 3_axis,
            pee, sit_down, wave_hand, stretch, wave_body, swing,
            handshake, show_arm, push_up, dance,
            arm_up, arm_mid, arm_down, climb_stairs
        """
        action_name = action_name.lower().replace("-", "_").replace(" ", "_")
        action = DOG_ACTIONS.get(action_name)
        if action is None:
            raise ValueError(f"Unknown action: {action_name}, supported: {list(DOG_ACTIONS.keys())}")

        XGOorder["ACTION"][1] = action["id"]
        self.xgo._XGO__send("ACTION")
        await asyncio.sleep(action["duration"])
        self.xgo.stop()

    async def grab(self, color: str):
        """
        根据颜色追踪并夹取物体
        Track and grab an object by its color

        :param color: 物体颜色，支持: red/green/blue/yellow
        """
        logger.debug(f"[grab] start, color={color}")
        color = color.lower()
        hsv_range = COLOR_RANGES.get(color)
        if hsv_range is None:
            raise ValueError(f"Unsupported color: {color}, supported: {list(COLOR_RANGES.keys())}")

        color_lower, color_upper = hsv_range
        pid = _PID()
        claw_pos = 210  # 夹爪闭合角度
        grabbed = False

        try:
            # 蹲下准备
            logger.debug("[grab] squatting...")
            self.xgo.translation(['z'], [75])
            await asyncio.sleep(0.3)
            self.xgo.attitude(['p'], [15])
            await asyncio.sleep(0.3)
            self.xgo.pace('slow')
            logger.debug("[grab] squat done")

            # 颜色追踪循环
            step = 0
            fail_count = 0
            for i in range(300):  # 最多追踪 ~30 秒
                frame = self._capture_cv_frame()
                if frame is None:
                    fail_count += 1
                    if fail_count % 10 == 1:
                        logger.debug(f"[grab] frame capture failed ({fail_count} times)")
                    await asyncio.sleep(0.1)
                    continue

                # 首帧诊断：保存图片 + 像素分析
                if i == 0:
                    debug_img = os.path.join(os.path.dirname(__file__), "grab_debug.jpg")
                    cv2.imwrite(debug_img, frame)
                    logger.debug(f"[grab] saved debug frame to {debug_img}")
                    logger.debug(f"[grab] frame: shape={frame.shape} dtype={frame.dtype}")
                    center = frame[120, 160]
                    logger.debug(f"[grab] center pixel RGB={center}")
                    avg_color = frame.mean(axis=(0, 1))
                    logger.debug(f"[grab] avg pixel RGB={avg_color.astype(int)}")
                    # 测试两种转换方式
                    hsv_val = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[120, 160]
                    logger.debug(f"[grab] center HSV={hsv_val}")
                    logger.debug(f"[grab] color range: lower={color_lower}, upper={color_upper}")
                    # 保存 HSV 通道图用于诊断
                    hsv_full = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                    cv2.imwrite(os.path.join(os.path.dirname(__file__), "grab_debug_h.jpg"), hsv_full[:,:,0])
                    cv2.imwrite(os.path.join(os.path.dirname(__file__), "grab_debug_s.jpg"), hsv_full[:,:,1])

                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                mask = cv2.inRange(hsv, color_lower, color_upper)
                match_count = cv2.countNonZero(mask)
                if i % 10 == 0:
                    logger.debug(f"[grab] mask match pixels: {match_count}/{mask.size}")

                mask = cv2.erode(mask, None, iterations=2)
                mask = cv2.dilate(mask, None, iterations=2)
                cnts = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]

                if len(cnts) > 0:
                    cnt = max(cnts, key=cv2.contourArea)
                    area = cv2.contourArea(cnt)
                    (cx, cy), radius = cv2.minEnclosingCircle(cnt)
                    logger.debug(f"[grab] tracking: cx={cx:.0f} cy={cy:.0f} radius={radius:.0f} area={area:.0f} step={step}")

                    if radius > 10:
                        # PID 水平纠偏
                        correction = pid.compute(cx, 160)
                        correction = max(-18, min(18, int(correction)))
                        self.xgo.move('y', correction)

                        # 前进追踪
                        if cy > 205 or cy == 0:
                            self.xgo.move('x', 0)
                        else:
                            self.xgo.move('x', 10)

                        # 到位判断：物体在画面底部且居中
                        if cy > 205 and abs(cx - 160) < 15:
                            step += 1
                        else:
                            step = 0

                        if step > 5:
                            logger.debug("[grab] object in position, starting grab")
                            self.xgo.stop()
                            grabbed = True
                            break
                else:
                    if i % 10 == 0:
                        logger.debug(f"[grab] no {color} object detected")
                    self.xgo.stop()

                await asyncio.sleep(0.1)

            if not grabbed:
                logger.debug("[grab] tracking timeout, grab failed")
                self.xgo.stop()
                return CommandTaskResult(
                    observe=True,
                    messages=[Message.new(role="user", name="__grab__").with_content(
                        Text(text=f"未能找到{color}色物体，夹取失败"),
                    )]
                )

            # 夹取动作序列（参考 dog_caw_api.py）
            logger.debug("[grab] claw open")
            self.xgo.claw(0)
            await asyncio.sleep(1)
            logger.debug("[grab] arm down (motor [52,53] -> [19,6])")
            self.xgo.motor([52, 53], [19, 6])
            await asyncio.sleep(0.5)
            logger.debug("[grab] arm reach (motor [52,53] -> [-10,80])")
            self.xgo.motor([52, 53], [-10, 80])
            await asyncio.sleep(2)
            logger.debug(f"[grab] claw close (pos={claw_pos})")
            self.xgo.claw(claw_pos)
            await asyncio.sleep(1.5)
            logger.debug("[grab] arm up (motor [52,53] -> [20,-20])")
            self.xgo.motor([52, 53], [20, -20])
            await asyncio.sleep(0.5)
            logger.debug("[grab] stand up")
            self.xgo.attitude(['p'], [0])
            await asyncio.sleep(0.5)
            logger.debug("[grab] arm hold (motor [52,53] -> [-13,-20])")
            self.xgo.motor([52, 53], [-13, -20])
            await asyncio.sleep(0.5)

            logger.debug("[grab] done")
            return CommandTaskResult(
                observe=True,
                messages=[Message.new(role="user", name="__grab__").with_content(
                    Text(text=f"已成功夹取{color}色物体"),
                )]
            )

        except Exception as e:
            logger.debug(f"[grab] exception: {e}")
            self.xgo.stop()
            raise e

    async def put_down(self, direction: str):
        """
        放下夹取的物体

        :param direction: 放下的方向，支持: left/right
        """
        direction = direction.lower()
        if direction not in ["left", "right"]:
            raise ValueError(f"Unsupported direction: {direction}, supported: left, right")

        try:
            # 转向指定方向
            if direction == "right":
                self.xgo.turn(-10)
            else:
                self.xgo.turn(10)
            await asyncio.sleep(6)
            self.xgo.stop()

            # 放下动作
            await asyncio.sleep(1.5)
            self.xgo.motor([52, 53], [0, 40])
            await asyncio.sleep(0.5)
            self.xgo.claw(0)  # 松开夹爪
            await asyncio.sleep(1)
            self.xgo.claw(127)
            await asyncio.sleep(1)
            self.xgo.reset()

            return CommandTaskResult(
                observe=True,
                messages=[Message.new(role="user", name="__put_down__").with_content(
                    Text(text=f"已向{direction}方向放下物体"),
                )]
            )

        except Exception as e:
            self.xgo.stop()
            raise e

    def _capture_cv_frame(self):
        """Capture a frame as numpy array (BGR) for OpenCV processing."""
        try:
            picam2 = Picamera2()
            config = picam2.create_preview_configuration(
                main={"format": "RGB888", "size": (320, 240)}
            )
            picam2.configure(config)
            picam2.start()
            frame = picam2.capture_array()
            picam2.stop()
            picam2.close()
            return frame
        except Exception:
            return None

    async def look(self):
        """
        获取当前摄像机图像
        Capture and return the current camera frame
        """
        img = self._capture_frame()
        if img is None:
            return CommandTaskResult(
                observe=True,
                messages=[Message.new(role="user", name="__look__").with_content(
                    Text(text="look失败,没有获取到视觉信息"),
                )]
            )
        return CommandTaskResult(
            observe=True,
            messages=[Message.new(role="user", name="__look__").with_content(
                Text(text="look成功,你只需要说你看到的视觉就可以了,不需要再次调用look"),
                Base64Image.from_pil_image(img),
            )]
        )

    async def context_messages(self):
        img = self._capture_frame()
        msg = Message.new(role="system", name="__xgo_vision__")
        if img is not None:
            msg.with_content(
                Text(text="This image is what you see from the robot dog's camera"),
                Base64Image.from_pil_image(img),
            )
        else:
            msg.with_content(Text(text="No vision available"))
        return [msg]

    def as_channel(self):
        chan = PyChannel(name="xgo", description="XGO机器狗")
        chan.build.command()(self.reset)
        chan.build.command()(self.move)
        chan.build.command()(self.action)
        chan.build.command()(self.grab)
        chan.build.command()(self.put_down)
        chan.build.command()(self.look)
        return chan
