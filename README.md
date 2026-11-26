# GE_Brain

Gui Rho's AI and LLM project. One component is named; the rest waits for a
directive.

| Folder | What it is | State |
|---|---|---|
| `GE_Light\` | The local AI: a small model on this machine, keeping every conversation, managing context, persona, and voice later | empty — structure to come |

## Tree

```
GE_Brain\
├── AGENTS.md      identity, scope, rules
├── NEXT_BUILD.md  queue
└── GE_Light\      awaiting the owner's directive
```

## What is deliberately absent

No `AGENTS.md`, no `.git` and no `memory\` inside `GE_Light` before its directive.
The owner said it is the biggest project of the workspace and would be detailed
after the refinement; scaffolding it early would invent a structure he has not
described.

## Where a file goes

| Kind | Folder |
|---|---|
| Model, conversation store, context, persona | `GE_Light\`, once its structure is stated |
| Notes about an increment | TOP1 `task\working\` |

## Verify

Nothing to run yet. The project holds one empty folder and three administration
files; `scripts\verify_environment.py` checks that they exist.
