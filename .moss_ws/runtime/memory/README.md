# Memory

Ghost 持久记忆存储，按 `session_scope` 隔离。

```
memory/
├── default/                  -- scope=default
│   ├── personality.md
│   ├── behavior_preference.md
│   ├── mood_base.md
│   ├── autobiographical_memory.md
│   ├── summary_memory.md
│   └── consciousness_memory.md
├── test/                     -- scope=test
└── live/                     -- scope=live
```

由 `SimpleMemoryChannel` 管理，通过 `moss-run-ghost --scope <scope>` 切换数据空间。
同一 scope 下所有 session 共享记忆，重启不丢。
