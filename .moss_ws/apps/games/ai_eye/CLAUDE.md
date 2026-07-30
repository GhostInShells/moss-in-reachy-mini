# AI Eye

Animated eye pair as minimal AI avatar. Ghost controls via Channel.

## Setup

```bash
cd .moss_ws/apps/games/ai_eye
uv sync
```

Dependencies: `pygame>=2.5.0`, `PySide6>=6.5.0`, `ghoshell-moss[host]`(dependencies/ 下 wheel)、
`lynn-project`(workspace 根 editable,提供 `framework.desktop`)。

启动时调用 `framework.desktop.register_window("games/ai_eye")` 上报窗口,
desktop channel 可对其 layout/focus/hide 等呈现操作。

## Window

The eye window is a **frameless, transparent PySide6 widget** — no title bar
or min/close/maximize buttons; only the two eyes float on the desktop (always
on top). Eye drawing stays in pygame, rendered to an offscreen SRCALPHA surface
and blitted into the Qt window each frame.

- **Move**: drag anywhere on the window body.
- **Resize**: drag the right edge, bottom edge, or bottom-right corner (8px grip).
  Eyes scale with the window.
- **Quit**: press `ESC` (or end the ghost session, which closes the window).

## Commands

- `look_at(x, y)` — gaze direction (0..1 normalized); disables auto-drift
- `dilate(amount)` — pupil size (0=pinhole, 1=fully dilated)
- `blink()` — trigger single blink
- `set_expression(name)` — preset: neutral/curious/surprised/focused/sleepy/thinking/speaking
- `thinking()` — shortcut: thinking expression + auto-gaze drift
- `speaking()` — shortcut: speaking expression (dilated, fast blinks)
- `idle()` — back to neutral with auto-gaze drift

## Stream Subscriptions

- `voice/state` — switches to "curious" expression + center gaze when user speaks (PTT)
- `vision/face` — tracks face position from vision app for natural gaze following
- `gomoku/state` — reacts to game events (thinking on human move, speaking on AI move, surprised on game over)

## Auto-behavior

- Random blinks every 1.5-7s (interval varies by expression)
- Breathing pupil oscillation (~5s cycle) for "alive" look
- Idle gaze drift — eyes slowly wander when no target is set
- Gaze and dilation use smooth lerp interpolation
- Voice attention timeout (30s) prevents stuck state if voice process dies
