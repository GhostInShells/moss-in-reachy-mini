---
# Mode 元数据（YAML frontmatter）。
# 以下字段由 moss modes create 自动填充，也可以手动编辑。
apps:
  - '*/*'           # 允许的 app 白名单。'*/*' = 全部公开 app
                    #   group/* = 某个 group 下所有 app
                    #   _ 前缀（如 _private/app）= 禁止访问
bringup_apps: ['body/reachy_mini']    # 启动时自动 bringup 的 app 列表
ctml_version: ''    # 留空使用默认 CTML 版本
description: ''     # 一行描述
name: 'default'     # mode 名称（与目录名一致）
---
