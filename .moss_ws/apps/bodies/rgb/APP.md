---
arguments: ''
description: 'WS2812B RGB LED strip control over serial USB — provides set_led, set_all, fill_color, clear, rainbow, breath, bpm_flash commands'
executable: uv
respawn: false
script: main.py
workers: 1
---

WS2812B RGB LED strip control — serial USB communication, 7 commands including basic control and animated effects