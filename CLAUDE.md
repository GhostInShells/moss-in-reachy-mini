# MOSS Start (MANDATORY)

At the beginning of EVERY conversation, BEFORE any other tool calls, file reads, code searches, or responses, you MUST run:

```
moss start
```

This is a **blocking prerequisite**. Do NOT skip it. Do NOT do anything else first — no exceptions. The output contains the MOSS cognitive map that is required context for all subsequent work in this project.

---

This repository is currently in the middle of a **MOSS upgrade**.

Do not assume the old project architecture or previous business-level descriptions are current. The codebase is being migrated toward the newer MOSS conventions, and development context should be recovered from the MOSS features workflow first.

## Current Focus

- The active work is upgrading this project to the newer MOSS version.
- The new MOSS version provides a `features` mechanism for AI-native development tracking.
- All non-trivial development work should be maintained under this features mechanism.
- Business-layer descriptions are intentionally omitted here until the upgrade context stabilizes.

## Features Workflow

Use the MOSS features CLI as the source of development context:

```bash
uv run moss features --help
uv run moss features specification
uv run moss --ai features list
```

At the start of a development session, run:

```bash
uv run moss --ai features list
```

This discovers active workstreams and prevents the user from having to re-explain upgrade context.

## Working with Features

A feature workstream is for development work that has decisions worth preserving: motivation, key decisions, rejected alternatives, exploration paths, and non-obvious implementation methods.

Use features for:

- MOSS upgrade work that spans sessions or commits
- Design choices that future AI agents need to understand
- Migration paths, dead ends, and pivots
- Non-trivial implementation patterns

Do not create or update a feature for trivial changes such as typos, one-line fixes, or work where the commit message alone is enough.

Relevant commands:

```bash
uv run moss features list
uv run moss features status
uv run moss features status <name>
uv run moss features create <name>
uv run moss features set-status <name> <status>
```

Valid statuses are:

```text
draft | in-progress | completed | abandoned | blocked
```

## Commit Discipline

When a commit contains code changes for a feature, the corresponding `FEATURE.md` must be updated in the same merge-boundary commit.

For feature-related commits:

- Update the feature's `updated` date.
- Record meaningful decisions, rejected alternatives, or migration notes.
- Do not use `FEATURE.md` as a fine-grained task log.
- When feature work is done, mark it completed with:

```bash
uv run moss features set-status <name> completed
```

The code remains authoritative. If a `FEATURE.md` conflicts with current code, trust the code and update the feature file.

## Development Guidance

Before starting non-trivial work:

1. Run `uv run moss --ai features list`.
2. Read the relevant `FEATURE.md` with `uv run moss features status <name>` or by opening the file directly.
3. Continue an existing workstream when the work belongs to the same motivation and decision set.
4. Create a new workstream only when the work introduces a genuinely new motivation or decision set.

Keep this file focused on current MOSS upgrade workflow. Do not reintroduce broad business, hardware, or legacy architecture documentation here until the upgrade settles.
