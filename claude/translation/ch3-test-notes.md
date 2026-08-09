# Chapter 3 Test Notes (python-test-writer)

Tests only. No production Python code was written or modified. All 16
new test files were verified to `py_compile` cleanly and to fail pytest
collection **only** with `ModuleNotFoundError` for the not-yet-implemented
`src.core.gridrl`, `src.core.gadget.math.logarithmic_decay`, and
`src.chapters.ch3` / `run.ch3` modules -- i.e. the tests are ready to
drive core-converter and chapter-converter, not broken specifications.

## Java tests translated

* `TestEnvironmentSplittingPath.java` -> `tests/chapters/ch3/test_environment_splitting_path.py`.
  CSV-parametrized cases translated to `pytest.mark.parametrize` tuples
  directly; the `ParamGridTestDecoder` helper record was not translated
  (it only existed to work around JUnit's `@CsvSource` typing, not needed
  in Python). Added one extra case: `step` raises for an invalid action
  (West), which Java's `@CsvSource` structurally can't express (it only
  lists valid rows, with invalid ones commented out as "not possible").
* `TestSplittingPathPolicyOptimal.java` -> `test_splitting_path_policy_optimal.py`.
  Java samples one random state via `SetUtils.getAnyFromSet`; since the
  policy is deterministic, this translation parametrizes over **every**
  member of `statesExceptSplit` instead of one random draw -- strictly
  stronger, and avoids introducing unseeded randomness into a test.
* `TestSplittingPathPolicyRandom.java` -> `test_splitting_path_policy_random.py`.
  Kept Java's set-membership style for a single draw, and added a
  statistical test (200 draws) asserting *both* N and S outcomes are
  reachable, since set-membership alone wouldn't catch an "always picks
  N" bug.
* `TestStateValueMemoryGrid.java` -> `tests/core/gridrl/test_state_value_memory_grid.py`
  (core-level, per ch3-analysis.md section 7's note that this Java file
  is CORE material misplaced in the ch3 package). All 4 original cases
  translated plus additional fit-ordering/learning-rate-placement tests.
* `TestTabularMemory.java` -- **confirmed and skipped**. I read the file
  directly: it imports and exercises `chapters.ch2.domain.fitting.TabularMemory`
  and `chapters.ch2.factory.FittingParametersFactory` exclusively --
  genuinely chapter-2 material misplaced in the ch3 Java test package, not
  chapter-3 content. It is already covered by
  `tests/chapters/ch2/test_tabular_memory.py`. Not translated here, per
  the task instructions.
* `ParamGridTestDecoder.java` -- test-only JUnit helper, superseded by
  plain `pytest.mark.parametrize` tuples; not translated as a standalone
  helper.

## Additional tests added (beyond direct Java translation)

* **New core `gridrl` package tests** (nothing existed in Python before
  this): `test_state_grid.py`, `test_action_grid.py`,
  `test_step_return_grid.py`, `test_informer_grid_params.py` (default
  interface-method behavior via a fake informer test double),
  `test_state_value_memory_grid.py` (extends the Java-derived tests with
  exact update-formula and error-computation-order tests).
* **New core `LogarithmicDecay` tests** (no Java test exists):
  `tests/core/gadget/math/test_logarithmic_decay.py`. Covers the closed-form
  formula, boundary values, the degenerate constant-schedule case
  (`start == end`, exactly chapter 3's own usage), and precondition
  violations.
* **New chapter-3 tests** for classes Java's own suite only exercises
  indirectly: `test_environment_parameters_splitting_factory.py` (pins
  the exact 6x3 grid layout: walls, split state, goals, rewards),
  `test_informer_splitting.py`, `test_start_state_suppliers.py`
  (statistical coverage of the random supplier + the unused fixed
  supplier), `test_evaluator_dependencies_factory.py` (pins the
  degenerate constant-0.01 learning rate and discount=1.0 wiring), and
  the centerpiece `test_policy_evaluator_splitting_path.py`, which
  hand-verifies the exact update arithmetic (see below).

## RL correctness -- what `test_policy_evaluator_splitting_path.py` pins down

Using a constant-start-state test double (no seeding needed) with the
deterministic optimal policy, one test hand-calculates 3 iterations of
`(4,2) --East--> (5,2), reward=1.0` with constant lr=0.5, discount=1.0:
values `0 -> 0.5 -> 0.75 -> 0.875` and `error_list == [0.5, 0.25, 0.125]`
exactly. Separate tests isolate each failure mode named in the brief:
bootstrapping off `s_next` (not `s`), discount-factor placement
(multiplies only the bootstrapped value, not the reward), terminal states
not being specially zeroed, `error_list` cleared at the start of
`evaluate`, the **documented Java quirk** that `error_list` stores the
*post*-update residual `|target - new_value|` rather than the pre-update
TD error, and that the learning rate is indexed by iteration count `i`
(via a genuinely-decaying schedule), not by per-state visit count.

## Plotting coverage

`tests/chapters/ch3/test_plotting.py` covers both chapter-3 plots:

* **Heat map** (`StateValueMemoryPlotter`): grid shape, wall cells show
  `"."`, terminal cells show `"."` even when a value was written there
  (Java writes are irrelevant to terminal cells since the plotter checks
  wall/terminal membership first), open cells show the value rounded to
  2dp, unwritten open cells show the default `"0.00"`, the rendered plot's
  text annotations correspond exactly to `get_string_grid()`'s data, and
  rendering to a buffer doesn't raise.
* **Logarithmic-decay line chart**: one line per starting value, x-data =
  `range(iteration_end)`, y-data matches `LogarithmicDecay.calc_out`
  exactly, axis labels ("Iteration" / "Learning rate (%)"), and legend
  labels.

**Documentation vs. Java-source discrepancy found and resolved in favor
of the Java source** (per CLAUDE.md: "If documentation and Java code
disagree, report the inconsistency" -- "the Java source code is the
authority"): ch3-analysis.md section 3 describes the decay chart's
per-line legend labels as "the starting value as a string (e.g. `"90"`,
`"50"`, `"10"`)". Reading `RunnerLogarithmicDecay.java` directly shows
`START_LIST` is `List.of(90d, 50d, 10d)` (Java `double` literals) and the
label is built via `String.valueOf(start)` on the unboxed double, which
Java renders as `"90.0"`, `"50.0"`, `"10.0"` (with the trailing `.0`), not
`"90"`/`"50"`/`"10"`. The test (`test_decay_plot_legend_labels_match_java_string_value_of_double`)
follows the Java source exactly.

## Runner coverage

Both `run/ch3/runner_*.py` modules are specified (not yet implemented) to
expose a `main(...)` function with overridable keyword parameters and a
`show: bool` flag, following the precedent already set by
`tests/chapters/ch2/test_runner_smoke.py`. This is a **required
translation decision**, not optional, because
`RunnerPolicyEvaluatorSplittingPath.java` hard-codes both `NOF_FITS =
1_000` and the policy choice as a **static field**
(`static Policy polChosen = Policy.OPTIMAL; // change if desired`) rather
than any kind of argument -- chapter-converter must make the runner
accept `n_fits` and `policy` as parameters (returning `(dependencies,
ax)`) for it to be testable at small scale, per this agent's explicit
instruction to document (not silently work around) hard-coded runner
parameters. `runner_logarithmic_decay.main(...)` similarly must accept
`starts`, `out_end`, `iteration_end`, `show` and return the chart `Axes`.
Tests run tiny workloads (`n_fits=20`, `iteration_end=51`) plus one
`n_fits=500` sanity check that the optimal policy learns a positive value
near the coin goal -- no book-scale (1000/10001-sample) runs.

## Core interfaces assumed

* `core.gridrl`: `StateGrid` (frozen dataclass, `x`/`y` int fields, `.of()`
  factory, `apply_action`, `clip(xy_min, xy_max)` with plain `(int,int)`
  tuple bounds reusing `src.core.util.math_util.clip`); `ActionGrid` (Enum
  with `.delta_x`/`.delta_y`/`.arrow`, `str()` returns the arrow,
  `get_all_actions()`, `max_nof_actions()`, `random()`); `StepReturnGrid`
  (frozen dataclass + `of`/`of_not_terminal`/`of_terminal_fail`
  factories); `InformerGridParamsI` as an **ABC with concrete default
  methods** for `is_terminal`, `validate_state_and_action`,
  `validate_terminal_state` (resolving ch3-analysis.md section 10's
  open "Protocol vs. interface" question: a bare `Protocol` cannot supply
  shared default-method logic to structurally-conforming subclasses, so
  an ABC is required here, unlike the pure-signature `EnvironmentGridI`/
  `StartStateSupplierGridI`, which have no default logic and are left as
  `Protocol`s with no dedicated core tests since Java's own suite doesn't
  test bare interfaces directly either); `StateValueMemoryGrid` (dict-backed,
  `.of()`/`.create_zero_default()`, `read`/`write`/`fit`, `fit` returns
  the pre-update TD error).
* `core.gadget.math.LogarithmicDecay`: `.of(out_start, out_end,
  time_end)`, `calc_out(time)`, raising `ValueError` on the same
  preconditions Java validates (`time_end > 0`, `0 <= time <= time_end`).

## Unresolved ambiguities / flagged for chapter-converter

1. **Runner hard-coded parameters** (see "Runner coverage" above) --
   `main()` must accept `n_fits`/`policy`/`show` (policy-evaluator) and
   `starts`/`out_end`/`iteration_end`/`show` (logarithmic-decay); this is
   a required deviation from Java's static-field/hard-coded-constant
   style, not optional.
2. **`String.valueOf(double)` legend-label quirk** -- see "Plotting
   coverage" above; `ch3-analysis.md` should probably be corrected too,
   but the Java source is authoritative and the test follows it.
3. **Diagnostic post-update residual in `error_list`** (ch3-analysis.md
   section 10) -- preserved exactly per CLAUDE.md, even though it reads
   as slightly unusual; flagged again here so chapter-fixer doesn't
   "clean it up" to the more natural pre-update TD error later.
4. **`StartStateSupplierGridRandomSplitting` rebuilding parameters/informer
   on every call** (ch3-analysis.md section 10) -- tests here only assert
   the resulting *distribution* of returned states, not the internal
   caching strategy, so either a literal per-call rebuild or a
   construct-once-and-reuse simplification will satisfy these tests; a
   Python translator is free to simplify, per the analysis doc's own
   suggestion.
5. **`EnvironmentParametersSplitting.split_state` modeled as a
   frozenset with one element** (mirroring Java's odd `Set<StateGrid>
   splitState` field) rather than a bare `StateGrid` -- kept for
   structural parity with the Java record per CLAUDE.md's "Python and
   Java implementations should remain easy for book readers to compare";
   `test_environment_parameters_splitting_factory.py::test_split_state_is_2_1`
   checks it as a set of one element accordingly. A translator judging a
   bare `StateGrid` field cleaner would need to update that one test
   assertion (not add a new file).
