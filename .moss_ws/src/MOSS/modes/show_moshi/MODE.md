---
apps:
- browsers/*
- games/*
- tools/*
- ui/*
- sensors/*
- web/*
- im/*
- utility/*
- genkits/*
bringup_apps: [
#    "tools/screen_capture",
    "ui/reflex",
    "ui/moshi",
    # "im/feishu",
     "sensors/audio_capture",
     "sensors/listener",
#    "games/ai_eye", 
    # "sensors/vision",
    "web/resource_server",
#    "tools/audio_player",
    "utility/reminder",
<<<<<<< HEAD
    "genkits/image"
=======
    "utility/email",
    "genkits/image",
    "genkits/video",
    "tools/resource_channel"
>>>>>>> 906a0a7 (feat:resouce channel app独立，去除relfex资源展示)
]
ctml_version: ''
description: show模式
name: show_moshi
---