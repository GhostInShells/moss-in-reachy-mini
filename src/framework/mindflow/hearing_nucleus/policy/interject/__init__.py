"""句中应和决策(design/reaction-policy.md §6.3,原名 backchannel)。

policy.WordPoolInterjectPolicy: 时长+ghost 状态→是否应和+词,渲染 say CTML。
词池与节奏参数在 words.yml,经 ConfigStore 读取并缓存。
"""
