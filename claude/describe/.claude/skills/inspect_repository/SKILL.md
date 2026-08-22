---
name: inspect_repository
description: Use first when documenting an unfamiliar Python codebase. Scans ../../src, ../../run, and ../../tests to produce an inventory of files, folders, entry points, and third-party dependencies before any deeper analysis happens.
---

# Inspect Repository

Build a factual inventory of the codebase before interpreting it.

## Steps

1. List the full folder tree under `../../src` (core library at `src/core`, chapter code at `src/chapters/chNN`) — respect `.gitignore`, skip `__pycache__` and other caches.
2. List entry points under `../../run/chNN/runner_*.py` — these are the scripts that actually execute the chapter code.
3. Identify dependency sources: `../../pyproject.toml`, `requirements*.txt`. List external packages actually imported in the code.
4. Note test locations under `../../tests` (mirrors the `src` structure) and any config files.
5. Flag anything unusual: generated code, vendored third-party code, very large files, dead/unused modules.

## Output

A structured inventory (folder tree + entry points + dependencies + tests/config + anomalies). This is raw input for `analyze_architecture` and `analyze_code` — do not interpret design intent here, just report what exists.
