# Codebase Documentation — Conventions

Rules for `results/code-overview.md`, the deliverable produced by the `write_codebase_docs` skill.

## Structure

Write the document in this order:

1. **Overview** — one paragraph: what the codebase does, who/what runs it, and its main entry point(s).
2. **Architecture** — the components identified by `analyze_architecture`, their responsibilities, and how data/control flows between them. Use a short diagram (mermaid or ASCII) only if it clarifies flow that prose can't.
3. **Modules** — one subsection per significant module from `analyze_code`: responsibility, key classes/functions, non-obvious behavior. Skip trivial or generated modules.
4. **Dependencies** — third-party packages actually imported, from `inspect_repository`, with why each is used if not obvious from its name.
5. **Running & Testing** — how to install, run, and test the project, based on what `inspect_repository` found (entry points, test locations, config files).

## Style rules

- Write for a reader new to the codebase who needs to get oriented fast — not for someone who already knows it.
- Prose and short lists over exhaustive enumeration. Don't document every file — document what matters to understanding the system.
- Every claim must be traceable to something actually observed in the code. Don't infer intent or design rationale that isn't visible.
- Use `file_path:line_number` references when pointing at specific code, so the reader can navigate directly.
- No filler sections ("Introduction", "Conclusion", "Future Work") — every section must carry information.

## Maintenance

- `results/code-overview.md` is **overwritten**, not appended, on each run of `write_codebase_docs` — it always reflects the current state of `../../src`, `../../run`, and `../../tests`, not a history of changes.
- `review_docs` checks the output against this file's rules and against the actual codebase before the documentation is considered finished.
