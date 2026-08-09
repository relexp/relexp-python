# CLAUDE.md

This repository contains the Python implementation of the code examples
from *Reinforcement Learning Explained*.

The corresponding Java repository is located at:

`C:/JavaCode/relexp-java`

The Java repository is the reference implementation and is strictly read-only.

Never modify, create, rename, move, delete, reformat, or commit files in:

`C:/JavaCode/relexp-java`

All generated and modified files must be inside this Python repository.

---

## Documentation

Before translating a chapter, use the Java documentation when available:

`C:/JavaCode/relexp-java/docs/CODE_ORGANIZATION.md`

`C:/JavaCode/relexp-java/docs/HOW_TO_USE.md`

`C:/JavaCode/relexp-java/docs/chapter-N.md`

Documentation provides architectural and educational context.

The Java source code is the authority for actual behavior.

If documentation and Java code disagree, report the inconsistency.

---

## Python structure

Keep the Python project conceptually close to the Java project.

This `CLAUDE.md` and the `.claude/` agents live in a `claude/` tooling
subfolder inside the `relexp-python` repository. `src/`, `run/`, and
`tests/` live one level up, at the repository root — never inside
`claude/`. Only `translation/` (agent notes and reports) belongs inside
`claude/`.

Typical structure (relative to the repository root, i.e. one level above
this file):

```text
src/
  chapters/
    ch2/
    ch3/
    ...
  core/

run/
  ch2/
  ch3/
  ...

tests/
  chapters/
  core/

claude/
  translation/
```

Shared Java code under:

`C:/JavaCode/relexp-java/src/main/java/core`

should normally be translated into:

`../src/core`

Chapter-specific Java code under:

`C:/JavaCode/relexp-java/src/main/java/chapters/chN`

should normally be translated into:

`../src/chapters/chN`

Java runners under:

`C:/JavaCode/relexp-java/src/run/java/chN`

should normally be translated into:

`../run/chN`

Java tests under:

`C:/JavaCode/relexp-java/src/test/java/chapters/chN`

should normally be translated into:

`../tests/chapters/chN`

Do not duplicate shared core functionality inside chapter packages.

---

## Translation principles

Preserve:

* reinforcement-learning algorithms
* mathematical behavior
* state transitions
* actions
* rewards
* policies
* memories
* trainers
* learning-rate behavior
* discount factors
* terminal conditions
* episode logic
* important parameters
* observable runner behavior
* meaning of plots

Do not perform a literal Java-to-Python translation.

Prefer idiomatic Python:

* snake_case
* type hints
* dataclasses where useful
* Python collections
* simple functions and modules
* pathlib where appropriate

Avoid unnecessary Java-style boilerplate such as getters, setters,
wrapper classes, and interfaces that provide no value in Python.

However, do not redesign the architecture aggressively.

The Java and Python implementations should remain easy for book readers
to compare.

---

## Core dependencies

Chapter code may depend on shared Java code under:

`C:/JavaCode/relexp-java/src/main/java/core`

Before translating a chapter, identify all required core dependencies.

Translate missing shared dependencies into:

`../src/core`

Reuse already translated core functionality.

Do not translate unrelated core code.

Do not create chapter-local copies of shared core functionality.

---

## Plotting

Use Matplotlib as the default plotting library.

Use NumPy where useful.

Translate what the Java plot represents, not the API of XChart,
JFreeChart, or other Java plotting libraries.

Preserve:

* plotted quantities
* axes meaning
* labels
* legends
* ordering
* relevant ranges
* educational meaning

Animations are not required.

Prefer plotting functions that return figure or axes objects so they can
be tested.

Interactive runners may call `plt.show()`.

---

## Runners

Runnable examples are part of the translation.

Every relevant Java runner for a chapter should have a corresponding
Python runner.

Runner files should remain small and mainly:

1. configure parameters
2. build objects
3. train or evaluate
4. collect results
5. plot results

Do not put reinforcement-learning algorithms directly in runner files.

---

## Tests

Tests are part of the translation.

Translate relevant Java tests and add small behavioral tests when useful.

Do not:

* delete failing tests
* skip tests
* weaken assertions merely to make code pass
* change tolerances merely to hide numerical errors
* hard-code implementation values only to satisfy tests

Plot tests should verify plot meaning and data, not exact pixels.

Runner smoke tests should use small workloads where practical.

---

# Commands

## start-python <N>

Translate chapter `<N>` from Java to Python.

`<N>` is the chapter number supplied by the user.

Pass the same chapter number `<N>` to every agent in the workflow.

Example:

`start-python 2`

means:

* `java-analyzer` analyzes chapter 2
* `python-test-writer` creates tests for chapter 2
* `core-converter` translates shared core dependencies required by chapter 2
* `chapter-converter` translates chapter 2 and its runners
* `python-fixer` fixes failures related to chapter 2
* `python-reviewer` reviews chapter 2

### Workflow

Use the agents in this order:

1. `java-analyzer`
2. `python-test-writer`
3. `core-converter`
4. `chapter-converter`

Then run all relevant Python tests for chapter `<N>` and its required core code.

If tests fail:

5. use `python-fixer` with chapter `<N>`
6. run the relevant tests again
7. repeat the fixer/test loop until:

   * all relevant tests pass, or
   * 5 repair iterations have been attempted

Do not stop after the first failed test run.

After the test/fix loop:

8. use `python-reviewer` with chapter `<N>`

The final review must include:

* test status
* runner status
* plotting status
* comparison with Java behavior
* unresolved issues

A chapter translation is not complete merely because Python files have
been generated.

It is complete only after tests, runners, and plotting have been checked.

---

## start-test <N>

Create or improve tests for chapter `<N>`.

Pass `<N>` to:

`python-test-writer`

Then run the relevant chapter and core tests.

Do not modify production Python code as part of this command.

---

## start-fix <N>

Fix concrete test or runner failures for chapter `<N>`.

Pass `<N>` to:

`python-fixer`

After the fix, rerun the relevant tests.

Prefer the smallest reasonable implementation change.

---

## start-review <N>

Review an already translated chapter `<N>`.

Pass `<N>` to:

`python-reviewer`

Compare the Python implementation with the Java reference.

Check:

* algorithms
* tests
* runners
* plotting
* dependencies
* imports
* duplicated code
* obvious mistakes
* reinforcement-learning correctness

Do not modify the Java repository.

---

## start-runner <N>

Check runnable examples for chapter `<N>`.

For each relevant Java runner under:

`C:/JavaCode/relexp-java/src/run/java/chN`

verify that a corresponding Python runner exists under:

`../run/chN`

Run lightweight smoke executions where practical.

Verify that each runner:

* imports correctly
* constructs the intended objects
* performs training or evaluation
* produces expected results
* creates the expected plots

Do not use unnecessarily long training runs for smoke testing.

---

## Safety rule

`C:/JavaCode/relexp-java` is always read-only.

When in doubt:

read Java, write Python.
