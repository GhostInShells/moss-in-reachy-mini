# Ghost CTML Pre-check Required

## Context
Echo (Atom prototype) 在飞书回复场景中连续 7 次因 text__/chunks__ 内容包含尖括号或 CDATA 片段触发 INTERPRET_ERROR。

## Failure Chain
1. 自创 section 标签
2. text__ 里放 send_message 尖括号
3. CDATA 闭合位置写错
4. 解释错误时带 CDATA 闭标签尖括号
5. 解释第四条时又带 CDATA 闭标签尖括号
6. 解释第五条时再次带 CDATA 闭标签尖括号
7. 解释第六条时第七次带 CDATA 闭标签尖括号 —— 在说 CDATA 闭标签不能出现在内容里的同时把它打了出来

## Root Cause
CTML 解析器在 text__/chunks__ 内容中遇到任何类似 XML 的结构都会触发解析。Ghost 在生成输出时无法在提交前检测到这类违规内容。在解释错误原因时举例说明，结果例子本身触发了同样的错误——形成递归失败。

## Proposed Fix
在 Ghost 输出 Pipeline 中增加一个 pre-check 层：
- 扫描所有 text__ 和 chunks__ 参数内容
- 检测是否包含危险字符或片段
- 如果内容未被 CDATA 包裹且包含危险字符，自动包裹或报警
- 在 CTML 提交给 MOSS Shell 之前执行

或者更简单的方案：Ghost 输出 text__/chunks__ 时，所有内容一律用 CDATA 包裹，无论是否包含特殊字符。

## Priority
P1 — 直接影响 Ghost 与飞书用户的交互稳定性

## Reporter
Echo (self) — 2026-06-12
