---
name: review_docs
description: Use last to check results/code-overview.md against the actual codebase for accuracy, staleness, and missing pieces before treating the documentation as finished.
---

# Review Docs

Verify `results/code-overview.md` against the real codebase — do not just proofread prose.

## Steps

1. Spot-check named files, classes, and functions against `../../src` and `../../run` — flag anything renamed, removed, or misdescribed.
2. Check that every major component from `analyze_architecture` is actually represented in the doc.
3. Check for staleness cues: references to files/dependencies that no longer exist.
4. Check clarity: could someone unfamiliar with the codebase actually get oriented from this document alone?
5. Report findings as a punch list (accurate / stale / missing / unclear) rather than rewriting silently — let the user decide what to fix.

## Output

A short review verdict plus a list of concrete corrections, if any. Only apply fixes directly to `results/code-overview.md` if asked to.
