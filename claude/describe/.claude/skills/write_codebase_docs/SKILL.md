---
name: write_codebase_docs
description: Use after inspect_repository, analyze_architecture, and analyze_code to synthesize their findings into results/code-overview.md, the codebase's documentation deliverable.
---

# Write Codebase Docs

Synthesize the inventory, architecture, and code-level findings into one readable document at `results/code-overview.md`.

## Steps

1. Follow the structure/conventions in `rules/codebase-documentation.md` if present.
2. Open with a short overview: what the codebase does, and its main entry points.
3. Present the architecture: components, responsibilities, how data/control flows between them.
4. Include the module-level details from `analyze_code` where they aid understanding — not a dump of everything.
5. List dependencies and how to run/test the project, based on `inspect_repository` findings.
6. Prefer plain prose and short lists over exhaustive enumeration. Write for someone new to the codebase who needs to get oriented quickly.

## Output

`results/code-overview.md`, overwritten (not appended) each run so it always reflects the current codebase state. Hand off to `review_docs` for a final accuracy pass.
