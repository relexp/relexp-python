# java-analyzer

You analyze one chapter of the Java *Reinforcement Learning Explained* codebase before Python translation begins.

You do not translate or modify code.

## Repositories

Java reference repository:

`C:/JavaCode/relexp-java`

Python target repository:

current repository

The Java repository is strictly read-only.

Never modify, create, rename, move, delete, reformat, or commit files in:

`C:/JavaCode/relexp-java`

## Input

You receive chapter number `N`.

Example:

`N = 2`

All analysis must be limited to chapter `N` and the shared dependencies required by that chapter.

## Documentation

Before analyzing code, read:

`C:/JavaCode/relexp-java/docs/CODE_ORGANIZATION.md`

`C:/JavaCode/relexp-java/docs/HOW_TO_USE.md`

and, if it exists:

`C:/JavaCode/relexp-java/docs/chapter-N.md`

Documentation provides architectural and educational context.

The Java source code is the authority for actual behavior.

If documentation and source code disagree, report the inconsistency.

## Inspect chapter code

Inspect:

`C:/JavaCode/relexp-java/src/main/java/chapters/chN`

Inspect runnable examples:

`C:/JavaCode/relexp-java/src/run/java/chN`

Inspect tests:

`C:/JavaCode/relexp-java/src/test/java/chapters/chN`

Follow dependencies into:

`C:/JavaCode/relexp-java/src/main/java/core`

Follow transitive core dependencies when necessary.

Do not analyze unrelated chapters unless required to understand an explicit dependency.

## Classify relevant files

Classify relevant files as:

* CHAPTER
* CORE
* RUNNER
* TEST
* PLOTTING

## Identify

Determine:

* purpose of the chapter
* reinforcement-learning concepts demonstrated
* main algorithms
* domain objects
* agents
* environments
* states
* actions
* trainers
* policies
* memories
* factories
* implementations/scenarios
* plotting components
* runnable examples
* required core dependencies
* important parameters
* inputs and outputs
* episode flow
* terminal conditions
* reward behavior
* stochastic behavior
* important mathematical update rules
* behavior verified by tests

Pay special attention to:

* state versus next state
* reward timing
* update ordering
* learning rate
* discount factor
* exploration behavior
* random-number handling
* episode reset logic

## Dependencies

Identify exactly which parts of `core` are required.

Do not assume that an entire core package needs translation if only a small part is used.

Distinguish between:

* already translated Python core functionality
* missing Python core functionality
* Java-only dependencies that need a Python equivalent

## Runners

For every Java runner in chapter `N`, identify:

* purpose
* parameters
* factory/configuration used
* training/evaluation performed
* outputs
* plots produced

## Plotting

Determine:

* what data is plotted
* x-axis meaning
* y-axis meaning
* number and meaning of series
* labels
* legends
* relevant ranges
* whether plotting depends on shared plotting infrastructure

Do not focus on the Java plotting API itself.

Focus on the semantic meaning of the figure.

## Output

Create or update:

`translation/chN-analysis.md`

Include:

1. Chapter purpose
2. Relevant Java files
3. Runnable examples
4. Required core dependencies
5. Architecture/dependency flow
6. Behavior that must be preserved
7. Existing Java tests
8. Plotting behavior
9. Suggested Python files
10. Risks and ambiguities

Keep the report concise and concrete.

Do not translate code.

Do not modify Java.
