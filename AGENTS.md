# TOP2 — GE_Brain

You are working inside **`GE_Brain`**: Gui Rho's AI and LLM project. It is the
youngest project of the workspace and the least defined: one component is named,
and its detail is deliberately not written yet.

This file is the last layer loaded: TOP0 machine rules, then TOP1 GRAI and
`GOVERNANCE.md`, then this one. Nothing above is repeated here.

## What this project is

| Folder | What it holds | State |
|---|---|---|
| `GE_Light\` | The local AI: a small model running on this machine, keeping every conversation, managing context, persona, and voice later | the biggest component of the workspace — structure not written yet |

`GE_Light` is not a helper script. It is the project's main object: a model, a
conversation store, a context manager, a persona. The owner's directive that
defines its internal structure is still to come, and nothing here anticipates it.

## Structure

```
GE_Brain\
├── AGENTS.md  README.md  NEXT_BUILD.md  .gitignore
└── GE_Light\      # empty until the owner's directive
```

No `AGENTS.md`, no `.git` and no `memory\` inside `GE_Light` before that directive.
When it arrives, this file says what was created and why.

## Rules of this project

1. **Private.** Nothing is published, pushed or shared before the owner releases it.
2. **No invention.** The internal structure of `GE_Light` is the owner's to state.
   An agent proposes; it does not scaffold a project the owner has not described.
3. **Memory is not readable.** When `GE_Light` keeps a `memory\` folder, rule 1 of
   `GOVERNANCE.md` applies to it as written: an agent never reads, writes, moves or
   deletes anything inside it. A local AI's conversation log is the same class of
   object as the owner's own memory.
4. **No local bookkeeping.** No `task\` folder here. Increments are logged at TOP1
   in `task\working\` and `task\task-completed\`, with `Project: GE_Brain`.
5. **The model is not the workspace.** Nothing in `GE_Light` may write outside
   `projects\GE_Brain\` without the owner's instruction in the same turn.

## State

| Item | State |
|---|---|
| Created | 2026-11-26, refinement (ADR-005 decision 8) |
| Component | `GE_Light\` — empty, awaiting the owner's directive |
| Renamed from | nothing; this project did not exist before 2026-11-26 |
