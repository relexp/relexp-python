---
name: analyze_code
description: Use after analyze_architecture to go one level deeper into individual modules — key classes/functions, their responsibilities, and non-obvious logic — for the modules that matter most to the architecture.
---

# Analyze Code

Detail the important modules identified in `analyze_architecture` — not every file, only the ones that matter for understanding the system.

## Steps

1. For each significant module: list its public classes/functions and one line on what each does.
2. Call out non-obvious logic: algorithms, invariants, workarounds, anything a reader would misunderstand from the name alone.
3. Note key inputs/outputs and side effects (I/O, network calls, mutation of shared state).
4. Skip boilerplate, generated code, and trivial wrappers — depth here should track actual complexity, not file count.

## Output

Per-module notes (responsibility, key symbols, non-obvious behavior) for the modules that matter. This is the detail layer `write_codebase_docs` draws on when the architecture summary alone isn't enough.
