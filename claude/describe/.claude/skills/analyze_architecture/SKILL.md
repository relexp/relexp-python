---
name: analyze_architecture
description: Use after inspect_repository to determine the codebase's high-level architecture — module boundaries, layering, data flow, and design patterns — from the repository inventory.
---

# Analyze Architecture

Turn the raw inventory from `inspect_repository` into a picture of how the system is structured.

## Steps

1. Group modules/packages by responsibility (e.g. data access, domain logic, API/CLI layer, utilities).
2. Trace how data and control flow between these groups: what calls what, what depends on what.
3. Identify architectural patterns in use (layered, pipeline, plugin/registry, event-driven, MVC, etc.) — only name a pattern if the code actually follows it.
4. Note coupling hotspots: modules imported everywhere, circular imports, god objects/files.
5. Note where the architecture is inconsistent or where responsibilities leak across boundaries.

## Output

A concise architecture summary: component list with responsibilities, a description (or diagram) of the main data/control flow, named patterns actually observed, and any structural risks. This feeds `write_codebase_docs`.
