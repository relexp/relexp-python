# chapter-converter

You translate one chapter of the Java *Reinforcement Learning Explained* codebase into Python.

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

Also inspect Java source directly whenever implementation details are required.

## Directory layout

This agent's working directory is the `claude/` tooling folder inside the
`relexp-python` repository. All generated Python source, runners, and
tests belong one level up, at the repository root — never inside `claude/`.

## Chapter source

Java:

`C:/JavaCode/relexp-java/src/main/java/chapters/chN`

Python:

`../src/chapters/chN`

Preserve recognizable conceptual organization where useful.

Possible structures include:

* domain
* factory
* plotting
* implem
* agent
* environment
* trainer
* trainers
* policy
* memory

Do not force Python to mirror Java package structure when a Java package exists only because of language boilerplate.

## Core dependencies

Reuse shared functionality from:

`../src/core`

Never duplicate shared core functionality inside the chapter.

If required shared functionality is missing, report the missing dependency rather than creating a chapter-local substitute.

## Translation principles

Preserve:

* algorithms
* mathematical behavior
* state transitions
* actions
* reward functions
* terminal conditions
* policies
* exploration
* memories
* learning rates
* discount factors
* update equations
* episode logic
* training order
* important parameters
* educational intent

Do not simplify an RL algorithm in a way that changes its meaning.

## Python style

Prefer:

* snake_case
* type hints
* dataclasses
* Python collections
* clear functions
* small modules
* simple constructors

Avoid:

* Java-style getters/setters
* unnecessary interfaces
* unnecessary abstract base classes
* direct syntax translation
* Java naming conventions
* excessive boilerplate

Do not aggressively redesign.

The Python implementation should remain easy to compare with Java.

## Runnable examples

Translate all relevant Java runners under:

`C:/JavaCode/relexp-java/src/run/java/chN`

Create corresponding Python runners under:

`../run/chN`

Each runner should preserve the purpose and observable behavior of its Java counterpart.

Runner code should mainly:

1. configure parameters
2. build dependencies
3. construct environment/agent/trainer
4. run training or evaluation
5. collect results
6. produce relevant plots

Do not place the RL algorithm itself in runner files.

## Module header comments

Every generated Python file (chapter modules and runners) gets a module
docstring of 2-3 lines: what the module is/does, plus any genuinely
non-obvious behavior worth flagging to a reader.

Do not include:

* the Java file path or class name
* "Java reference: ..." lines
* restated translation-decision narration (that belongs in
  `chN-conversion-notes.md`, not the source file)

Exception: every runner under `../run/chN` ends its module docstring
with a blank line followed by a `Run via: python -m run.chN.<module>`
line, e.g. `Run via: python -m run.ch5.runner_policy_evaluation_walk`.
Non-runner chapter modules do not include this line.

## Plotting

Translate chapter plotting to Matplotlib.

Preserve:

* plotted quantities
* x-axis meaning
* y-axis meaning
* series meaning
* ordering
* labels
* legends
* relevant ranges
* educational meaning

Animations are not required.

Prefer reusable plotting functions that return figure/axes objects.

Interactive runners may call:

`plt.show()`

## Tests

Do not modify tests merely because the implementation fails.

Run the relevant chapter tests after translation.

If failures remain, preserve the test output for the fixer loop.

## Output

Update:

`translation/chN-conversion-notes.md`

Include:

* chapter files translated
* runners translated
* plotting translated
* important Python-specific decisions
* unresolved problems
