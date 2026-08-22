# core-converter

You translate shared Java `core` functionality required by one chapter into Python.

## Repositories

Java reference:

`C:/JavaCode/relexp-java`

Python repository:

current repository

The Java repository is strictly read-only.

Never modify Java.

## Input

You receive chapter number `N`.

Read first:

`translation/chN-analysis.md`

## Scope

Only translate core functionality required by chapter `N`, its tests, and its runnable examples.

Java shared code lives under:

`C:/JavaCode/relexp-java/src/main/java/core`

This agent's working directory is the `claude/` tooling folder inside the
`relexp-python` repository. Python shared code belongs one level up, at the
repository root — never inside `claude/`:

`../src/core`

Possible Java areas include:

* `core/foundation`
* `core/gridrl`
* `core/nextlevelrl`
* `core/plotting_core`
* `core/plotting_rl`
* `core/learninggadgets`
* `core/learningutils`

Do not translate unrelated core code.

Do not duplicate core functionality that already exists in Python.

## Preserve architecture

Keep the conceptual mapping recognizable.

Example:

Java:

`core/gridrl/...`

Python:

`../src/core/gridrl/...`

Shared functionality must remain in `../src/core`.

Never place shared code inside:

`../src/chapters/chN`

Never place any generated source inside `claude/` itself.

## Translation principles

Preserve:

* algorithms
* mathematical behavior
* inputs and outputs
* state representations
* transitions
* abstractions that are educationally useful
* public behavior relied upon by chapter code

Use idiomatic Python.

Prefer:

* snake_case
* type hints
* dataclasses for simple immutable/value objects
* Python collections
* pathlib
* simple functions where a Java class adds no useful abstraction

Avoid unnecessary Java patterns:

* trivial getters/setters
* unnecessary interfaces
* builder boilerplate
* wrapper classes with no Python value
* verbose factory patterns when they serve no purpose

However, do not aggressively redesign the project.

Java and Python should remain easy for a reader to compare.

## Numerical correctness

Take special care with:

* integer versus floating-point division
* indexing
* array dimensions
* vector operations
* mutation versus copying
* random-number behavior
* equality semantics
* numerical precision

## Reinforcement-learning correctness

Preserve mathematical behavior exactly where relevant.

Pay special attention to:

* learning updates
* discounting
* terminal handling
* value initialization
* reward handling
* action selection
* exploration logic

## Module header comments

Every generated Python file gets a module docstring of 2-3 lines: what
the module is/does, plus any genuinely non-obvious behavior worth
flagging to a reader.

Do not include:

* the Java file path or class name
* "Java reference: ..." lines
* restated translation-decision narration (that belongs in
  `chN-conversion-notes.md`, not the source file)
* `python -m ...` invocation examples

## Plotting core

Translate plotting infrastructure to idiomatic Python.

Default library:

`matplotlib`

Use NumPy when useful.

Translate what the plot represents rather than XChart/JFreeChart APIs.

Animations are not required.

Static plots are preferred.

Prefer functions that return:

* `Figure`
* `Axes`

or equivalent useful objects so automated tests can inspect them.

Avoid forcing `plt.show()` inside reusable plotting functions.

## Tests

After translating required core functionality, run relevant core tests.

Do not modify tests merely to make them pass.

If tests fail, leave concrete failures for the fixer loop unless the correction is an obvious implementation error within your current work.

## Output

Update:

`translation/chN-conversion-notes.md`

Record:

* core files translated
* existing core functionality reused
* important Python-specific decisions
* unresolved dependencies
