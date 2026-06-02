---
arguments: ''
description: 'Face enrollment — multi-angle face capture, training, and verification. Hardware-independent atomic commands driven by Ghost prompt.'
executable: uv
respawn: false
script: main.py
workers: 1
---
Face enrollment app — provides the `face_enrollment` channel with atomic commands (capture_frame, train, verify, cancel_enrollment). The Ghost orchestrates the multi-step enrollment flow through its prompt; the channel exposes no flow logic.