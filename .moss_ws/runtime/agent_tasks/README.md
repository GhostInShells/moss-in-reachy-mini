# Agent Tasks

后台 Agent 任务的工作目录，按 `session_scope` 隔离。

```
agent_tasks/
├── default/                  -- scope=default
├── test/                     -- scope=test
└── live/                     -- scope=live
```

由 `AgentTaskChannel` 管理，每个 scope 下存放该场景中启动的后台任务输出文件。
