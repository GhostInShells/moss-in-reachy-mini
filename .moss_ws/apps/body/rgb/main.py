"""RGB LED strip control app (WS2812B via serial USB)."""
import asyncio
import logging
import os
import random
import time
from typing import Optional

import serial_asyncio
from dotenv import load_dotenv

from ghoshell_moss import CommandError
from ghoshell_moss.core.blueprint.channel_builder import new_channel
from ghoshell_moss.core.blueprint.matrix import Matrix

from framework.rgb.serial import auto_detect_port

load_dotenv()

LED_COUNT = int(os.getenv("RGB_LED_COUNT", "55"))

# ── Serial helpers ───────────────────────────────────────────────────────────


def _make_send(writer_holder: list):
    """Return a _send that captures writer via mutable holder (list[StreamWriter | None])."""

    async def _send(cmd: str):
        writer = writer_holder[0]
        if writer is None:
            return
        try:
            writer.write((cmd + "\r\n").encode())
            await writer.drain()
        except Exception:
            pass

    return _send


def _make_stop_current_task(task_holder: list):
    async def _stop():
        task = task_holder[0]
        if task and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        task_holder[0] = None

    return _stop


# ── Command functions (registered only when serial is available) ─────────────


def _register_commands(chan, send, stop_current, task_holder):
    n = LED_COUNT

    @chan.build.command()
    async def set_led(index: int, r: int, g: int, b: int):
        """
        Set a single LED color.

        :param index: LED index (0-based)
        :param r: Red 0-255
        :param g: Green 0-255
        :param b: Blue 0-255
        """
        if index < 0 or index >= n:
            raise CommandError(message=f"LED index must be 0-{n - 1}")
        if not (0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255):
            raise CommandError(message="Color values must be 0-255")
        await send(f"LED {index} {r} {g} {b}")

    @chan.build.command()
    async def set_all(r: int, g: int, b: int):
        """
        Set all LEDs to one color.

        :param r: Red 0-255
        :param g: Green 0-255
        :param b: Blue 0-255
        """
        if not (0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255):
            raise CommandError(message="Color values must be 0-255")
        await send(f"ALL {r} {g} {b}")

    @chan.build.command()
    async def fill_color(start: int, end: int, r: int, g: int, b: int):
        """
        Set a range of LEDs to one color.

        :param start: Start index
        :param end: End index (inclusive)
        :param r: Red 0-255
        :param g: Green 0-255
        :param b: Blue 0-255
        """
        if start < 0 or start >= n or end < 0 or end >= n or start > end:
            raise CommandError(message=f"Invalid range, must be 0-{n - 1} with start <= end")
        if not (0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255):
            raise CommandError(message="Color values must be 0-255")
        await send(f"FILL {start} {end} {r} {g} {b}")

    @chan.build.command()
    async def clear():
        """Turn off all LEDs."""
        await send("CLEAR")

    @chan.build.command()
    async def rainbow(speed: float = 0.1, duration: float = 5.0):
        """
        Rainbow gradient cycling effect.

        :param speed: Color transition speed in seconds
        :param duration: Total effect duration in seconds
        """
        await stop_current()
        task_holder[0] = asyncio.create_task(_rainbow_task(send, speed, duration))

    @chan.build.command()
    async def breath(r: int, g: int, b: int, breath_time: float = 2.0, duration: float = 5.0):
        """
        Breathing light effect.

        :param r: Red 0-255
        :param g: Green 0-255
        :param b: Blue 0-255
        :param breath_time: One breath cycle duration in seconds
        :param duration: Total effect duration in seconds
        """
        await stop_current()
        task_holder[0] = asyncio.create_task(_breath_task(send, r, g, b, breath_time, duration))

    @chan.build.command()
    async def bpm_flash(bpm: int = 120, mode: str = "", duration: float = 5.0):
        """
        BPM-synchronized light effect.

        :param bpm: Beats per minute
        :param mode: Effect mode:
            all - full strip random color each beat
            alter - full strip random color each beat
            running - single dot chase, one new LED per beat
            gradient - full strip brightness 50/100% alternating
            meteor - 4 shooting stars, 3 steps per beat
            sparkle - 3 random LEDs per beat
            bounce - 2 balls from ends toward center
            strobe - 3 rapid flashes per beat
            fire - warm color cycle
            chase_clear - single dot clear-and-move
            cylon - red single dot bounce (Knight Rider)
            heartbeat - double pulse (strong-weak)
            disco - 4 rapid color changes per beat
            rainbow_pulse - hue rotates 30 degrees per beat
        :param duration: Total effect duration in seconds
        """
        await stop_current()
        task_holder[0] = asyncio.create_task(_bpm_flash_task(send, bpm, mode, duration))


# ── Effect tasks ─────────────────────────────────────────────────────────────


async def _rainbow_task(send, speed: float, duration: float):
    start = time.time()
    try:
        while time.time() - start < duration:
            for hue in range(0, 360, max(1, 360 // LED_COUNT)):
                h = hue / 60.0
                x = int(255 * (1 - abs(h % 2 - 1)))
                if 0 <= h < 1:
                    r, g, b = 255, x, 0
                elif 1 <= h < 2:
                    r, g, b = x, 255, 0
                elif 2 <= h < 3:
                    r, g, b = 0, 255, x
                elif 3 <= h < 4:
                    r, g, b = 0, x, 255
                elif 4 <= h < 5:
                    r, g, b = x, 0, 255
                else:
                    r, g, b = 255, 0, x
                await send(f"ALL {r} {g} {b}")
                await asyncio.sleep(speed)
    except asyncio.CancelledError:
        pass
    finally:
        await send("CLEAR")


async def _breath_task(send, r: int, g: int, b: int, breath_time: float, duration: float):
    start = time.time()
    try:
        while time.time() - start < duration:
            steps = max(1, int(breath_time / 0.1) // 2)
            for brightness in range(0, 256, max(1, 256 // steps)):
                await send(
                    f"ALL {int(r * brightness / 255)} {int(g * brightness / 255)} {int(b * brightness / 255)}"
                )
                await asyncio.sleep(breath_time / (2 * steps))
            for brightness in range(255, -1, -max(1, 256 // steps)):
                await send(
                    f"ALL {int(r * brightness / 255)} {int(g * brightness / 255)} {int(b * brightness / 255)}"
                )
                await asyncio.sleep(breath_time / (2 * steps))
    except asyncio.CancelledError:
        pass
    finally:
        await send("CLEAR")


async def _bpm_flash_task(send, bpm: int, mode: str, duration: float):
    beat_interval = 60.0 / bpm
    start = time.time()
    n = LED_COUNT

    spacing = n // 4
    meteor_pos = [i * spacing for i in range(4)]
    bounce_pos = [0, n - 1]
    bounce_dir = [1, -1]
    cylon_pos = 0
    cylon_dir = 1

    try:
        beat_count = 0
        while time.time() - start < duration:
            beat_count += 1
            beat_start = time.time()

            if mode == "all":
                r1, g1, b1 = random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)
                await send(f"ALL {r1} {g1} {b1}")

            elif mode == "alter":
                r1, g1, b1 = random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)
                await send(f"ALL {r1} {g1} {b1}")

            elif mode == "running":
                pos = (beat_count - 1) % n
                r1, g1, b1 = random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)
                await send(f"LED {pos} {r1} {g1} {b1}")

            elif mode == "gradient":
                r1, g1, b1 = random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)
                brightness = 0.5 + 0.5 * (beat_count % 2)
                await send(f"ALL {int(r1 * brightness)} {int(g1 * brightness)} {int(b1 * brightness)}")

            elif mode == "meteor":
                r1, g1, b1 = random.randint(100, 255), random.randint(100, 255), random.randint(100, 255)
                for i in range(4):
                    meteor_pos[i] = (meteor_pos[i] + 3) % n
                    await send(f"LED {meteor_pos[i]} {r1} {g1} {b1}")

            elif mode == "sparkle":
                for pos in random.sample(range(n), 3):
                    r, g, b = random.randint(150, 255), random.randint(150, 255), random.randint(150, 255)
                    await send(f"LED {pos} {r} {g} {b}")

            elif mode == "bounce":
                step = max(1, bpm // 60)
                r1, g1, b1 = random.randint(100, 255), random.randint(100, 255), random.randint(100, 255)
                for idx in range(2):
                    await send(f"LED {bounce_pos[idx]} {r1} {g1} {b1}")
                    new_pos = bounce_pos[idx] + bounce_dir[idx] * step
                    if new_pos >= n:
                        new_pos = n - 1
                        bounce_dir[idx] = -1
                    elif new_pos < 0:
                        new_pos = 0
                        bounce_dir[idx] = 1
                    bounce_pos[idx] = new_pos

            elif mode == "strobe":
                r1, g1, b1 = random.randint(150, 255), random.randint(150, 255), random.randint(150, 255)
                flash_interval = beat_interval / 8
                for _ in range(3):
                    await send(f"ALL {r1} {g1} {b1}")
                    await asyncio.sleep(flash_interval)
                    await send("CLEAR")
                    await asyncio.sleep(flash_interval)
                elapsed = time.time() - beat_start
                remaining = beat_interval - elapsed
                if remaining > 0:
                    await asyncio.sleep(remaining)
                continue

            elif mode == "fire":
                warm_colors = [
                    (255, random.randint(80, 160), 0),
                    (255, random.randint(40, 80), 0),
                    (random.randint(200, 255), random.randint(20, 50), 0),
                    (random.randint(150, 220), 0, 0),
                ]
                r, g, b = warm_colors[beat_count % len(warm_colors)]
                await send(f"ALL {r} {g} {b}")

            elif mode == "chase_clear":
                pos = (beat_count - 1) % n
                r1, g1, b1 = random.randint(100, 255), random.randint(100, 255), random.randint(100, 255)
                await send("CLEAR")
                await send(f"LED {pos} {r1} {g1} {b1}")

            elif mode == "cylon":
                await send("CLEAR")
                await send(f"LED {cylon_pos} 255 0 0")
                cylon_pos += cylon_dir
                if cylon_pos >= n:
                    cylon_pos = n - 2
                    cylon_dir = -1
                elif cylon_pos < 0:
                    cylon_pos = 1
                    cylon_dir = 1

            elif mode == "heartbeat":
                r1, g1, b1 = random.randint(150, 255), 0, 0
                lub = beat_interval * 0.12
                gap = beat_interval * 0.08
                await send(f"ALL {r1} {g1} {b1}")
                await asyncio.sleep(lub)
                await send("CLEAR")
                await asyncio.sleep(gap)
                await send(f"ALL {r1 // 2} 0 0")
                await asyncio.sleep(lub)
                await send("CLEAR")
                elapsed = time.time() - beat_start
                remaining = beat_interval - elapsed
                if remaining > 0:
                    await asyncio.sleep(remaining)
                continue

            elif mode == "disco":
                sub = beat_interval / 4
                for _ in range(4):
                    r, g, b = random.randint(100, 255), random.randint(100, 255), random.randint(100, 255)
                    await send(f"ALL {r} {g} {b}")
                    await asyncio.sleep(sub)
                continue

            elif mode == "rainbow_pulse":
                hue = (beat_count * 30) % 360
                h = hue / 60.0
                x = int(255 * (1 - abs(h % 2 - 1)))
                if 0 <= h < 1:
                    r, g, b = 255, x, 0
                elif 1 <= h < 2:
                    r, g, b = x, 255, 0
                elif 2 <= h < 3:
                    r, g, b = 0, 255, x
                elif 3 <= h < 4:
                    r, g, b = 0, x, 255
                elif 4 <= h < 5:
                    r, g, b = x, 0, 255
                else:
                    r, g, b = 255, 0, x
                await send(f"ALL {r} {g} {b}")

            elapsed = time.time() - beat_start
            remaining = beat_interval - elapsed
            if remaining > 0:
                await asyncio.sleep(remaining)

    except asyncio.CancelledError:
        pass
    finally:
        await send("CLEAR")


# ── Main entry ──────────────────────────────────────────────────────────────


async def main(matrix: Matrix) -> None:
    logger = matrix.logger

    channel = new_channel(
        name="rgb",
        description="WS2812B RGB LED strip control over serial USB",
    )


    port = auto_detect_port()
    serial_writer = None
    if port is not None:
        try:
            _, serial_writer = await serial_asyncio.open_serial_connection(
                url=port, baudrate=115200
            )
            logger.info("RGB: serial connected on %s", port)
        except Exception:
            logger.warning("RGB: failed to open serial port %s", port)

    if serial_writer is not None:
        writer_holder: list = [serial_writer]
        task_holder: list = [None]
        send = _make_send(writer_holder)
        stop_current = _make_stop_current_task(task_holder)
        _register_commands(channel, send, stop_current, task_holder)

        @channel.build.context_messages
        async def rgb_context():
            return [f"RGB LED strip available: {LED_COUNT} LEDs on {port}"]
    else:
        logger.warning("RGB: serial port not found, channel exposed without commands")

        @channel.build.context_messages
        async def rgb_context():
            return ["RGB LED strip NOT available: no serial port detected"]

    await matrix.provide_channel(channel)
    logger.info("RGB: channel provided, waiting for shutdown")

    try:
        while True:
            await asyncio.sleep(3600)
    except asyncio.CancelledError:
        pass
    finally:
        if serial_writer is not None:
            if task_holder[0] and not task_holder[0].done():
                task_holder[0].cancel()
                try:
                    await task_holder[0]
                except (asyncio.CancelledError, Exception):
                    pass
            await send("CLEAR")
            serial_writer.close()
        logger.info("RGB: shutdown complete")


if __name__ == "__main__":
    Matrix.discover().run(main)
