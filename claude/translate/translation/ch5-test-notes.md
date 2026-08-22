# Chapter 5 Test Notes (python-test-writer)

No production Python or Java files were created or modified. All files
listed below are new test files; chapter 5 production code does not
exist yet, so every new test file **fails at collection** with
`ModuleNotFoundError` right now -- confirmed deliberately (see
"Collection check" below). This is expected and is the target spec for
`core-converter`/`chapter-converter` to satisfy, not a bug in the tests.

## Collection check performed

`python -m pytest tests/chapters/ch5/ tests/core/gadget/math/test_moving_average.py --collect-only`
-> 26 errors, all `ModuleNotFoundError` for `src.chapters.ch5.*` /
`src.core.gadget.math.moving_average` (no syntax errors, no other
import failures). `python -m py_compile` on every new file passed.
The pre-existing suite (`tests/chapters/ch2,ch3,ch4`, `tests/core`) still
collects its 446 tests cleanly -- nothing existing was touched or broken.

## Files created

Core (1 new file):
* `tests/core/gadget/math/test_moving_average.py` -- new test for
  `core.gadget.math.MovingAverage` (window growth/sliding/`get_filtered`,
  matching Java's `MovingAverage.java` exactly). No Java test exists for
  this class either; needed because both dice's and the MC-vs-TD
  comparison runner's error-curve smoothing depend on it.

Chapter 5 (26 new files under `tests/chapters/ch5/`, plus `__init__.py`):

**Translated from the 4 existing Java test files** (all in `walk`,
per ch5-analysis.md section 7 -- dice/splitting have zero Java coverage):
* `test_environment_walk.py` <- `TestEnvironmentWalk.java` (all 6
  parameterized step cases, translated as `pytest.mark.parametrize`,
  no decoder class).
* `test_memory_walk.py` <- `TestMemoryWalk.java` (create/read-default/
  write-read-roundtrip/no-collision), plus `is_present`/`size` extras.
* `test_policy_evaluation_walk.py` <- `TestPolicyEvaluationWalk.java`
  (full 10,000-iteration convergence test, tolerance 1e-1, same values:
  value(2)~=-0.5, value(3)~=0.0, value(4)~=0.5). Kept at full Java scale
  deliberately -- this specific test's point IS convergence, and it's
  fast for a 3-state walk.

**New RL-correctness-critical domain tests** (no Java test exists for any
of these; this is the highest-value new coverage since Java's own test
suite never directly exercises the backward-return/first-visit/
learning-rate-indexing algorithm in isolation):
* `test_experiences_info.py` -- direct unit tests of `is_first_visit`'s
  "earliest forward index" semantics, including the `.orElse(0)` default
  edge case (querying a state absent from the episode).
* `test_episode_generator.py` -- pins the forward-simulation loop with a
  fake counting environment, specifically catching the "use s_next, not
  the current state, to drive the next step" bug class named in this
  agent's spec.
* `test_state_policy_evaluation_mc.py` -- the centerpiece: deterministic,
  hand-calculated tests (via fake episode generators, states as plain
  strings) pinning the backward discounted-return chain, episode-to-
  episode return-accumulator reset, first-visit-only updates using the
  FULL return from the true first occurrence, learning-rate indexed by
  episode/iteration (not per-state visit count), error_list clearing,
  and the exact error-recording formula (see discrepancy note below).
* `test_state_action_policy_evaluation_mc.py` -- the state-action
  sibling; focuses on the one thing that differs (keyed by (state,
  action) pair) plus re-verified first-visit/error-clearing invariants,
  since the two evaluator classes could easily diverge in translation.
* `test_evaluator_settings.py` -- `of` vs `of_random_action_also`
  defaults, `get_decaying_learning_rate()`.

**New implementation tests** (no Java coverage; written from the Java
source directly per ch5-analysis.md section 7's explicit recommendation):
* Walk: `test_action_walk.py`, `test_start_state_supplier_walk.py`
  (pins the `[2,4)` exclusive-upper-bound quirk -- x=4 never a start
  state), `test_grid_parameters_walk_factory.py` (pins the corrected
  `x_min=1`, not Java's buggy `xMin=0` -- see judgment call below),
  `test_walk_dependencies_factory.py`.
* Dice: `test_action_dice.py`, `test_state_dice.py` (incl. `is_valid`
  truth table), `test_dice_parameters.py`, `test_environment_dice.py`
  (throw/stop/second-throw-terminal/**bust-resets-sum-to-zero-with-
  reward-zero-not-negative** -- the chapter's most important documented
  quirk, made fully deterministic by choosing starting sums that
  guarantee the outcome regardless of the random draw), `test_state_
  action_memory_dice.py` (pins the deterministic-because-std=0
  `NormalSampler(4.0, 0.0)` default), `test_policy_dice.py` (pins both
  branches' mechanism at prob=0.0/1.0, plus the tie-break-to-Stop rule),
  `test_start_state_supplier_dice.py`, `test_dice_dependencies_factory.py`
  (pins `prob_random_action=1.0`, the shipped fully-random-policy quirk).
* Splitting: `test_environment_splitting_mc.py` (adapter round-trips
  chapter 3's `EnvironmentSplittingPath` exactly across 7 (state,action)
  cases; pins the `name()`="splitting" vs `NAME`="Splitting" case-mismatch
  bug), `test_policy_mc_splitting.py` (both policy adapters round-trip
  chapter 3's optimal/random policies), `test_start_state_supplier_
  most_left_splitting.py`, `test_splitting_dependencies_factory.py`.

**Plotting** (`test_plotting.py`, one consolidated file mirroring ch3's/
ch4's convention): walk single-row heat map (value-per-position,
terminal/fail positions always "."), dice two-action heat map (invalid
`(sum,count)` cells "."; unwritten-but-valid cells show the 4.0 default),
single-series and two-series (MC-vs-TD) error line charts -- legend
labels, axis labels (see x-label discrepancy note below), and data-
correspondence assertions (plotted text/y-data matches the source
memory/error list exactly), plus render-to-buffer smoke checks. Non-
interactive `Agg` backend throughout.

**Runners** (`test_runner_smoke.py`, one consolidated file): all 3 Java
runners (`RunnerPolicyEvaluationWalk`, `RunnerPolicyEvaluationDice`,
`RunnerPlotErrorVersusIterationForSplittingPath`) get an importable
`main(...)` with small, overridable iteration counts and `show=False`
smoke tests, following the exact ch3/ch4 precedent. The splitting-
comparison runner's smoke test also confirms the MC side's start-state
supplier was actually overridden to the random one (not silently
dropped), by checking it draws more than one distinct state.

## Judgment calls / deviations flagged for chapter-converter

1. **Factory function naming**: Java's `WalkDependenciesFactory.produce()`
   stays `produce()`; `DiceDependenciesFactory.dice()` was renamed to
   `produce()`; `SplittingDependenciesFactory.optimalPolicy`/
   `createSplittingRandomPolicy` were renamed to `produce_optimal_policy`/
   `produce_random_policy` -- for consistency with every other factory in
   this codebase (ch3/ch4 all use module-level `produce(...)` functions,
   not Java-style verb names). Documented inline in the relevant test
   files' docstrings.

2. **`GridParametersWalkFactory.produce()`'s x_min**: tests pin the
   semantically-intended `x_min=1` (matching R_FAIL at x=1), NOT Java's
   literal `.xMax(1).xMax(5)` typo (which leaves `xMin` at Java's `int`
   default of 0). Verified in ch5-analysis.md that both values are
   behaviorally identical given the actually-reachable state set
   {2,3,4}, so this is a case of preferring the evidently-intended value
   over a literal bug, per CLAUDE.md's "preserve behavior" principle --
   the Java typo is reported, not silently reproduced.

3. **IMPORTANT: corrected an inaccuracy in ch5-analysis.md section 6.**
   The analysis claims chapter 5's recorded MC error uses "the pre-update
   TD-style error... same convention already used by chapter 3's
   `PolicyEvaluatorSplittingPath.fit`." Reading both Java sources
   directly (both are quoted verbatim in
   `test_state_policy_evaluation_mc.py`'s module docstring) shows this is
   backwards: chapter 3 computes `abs(valueTar - memory.read(state))`
   **after** `memory.fit()` has already written the new value (a
   POST-update residual, confirmed by ch3's own existing test
   `test_error_list_records_the_post_update_residual_not_the_pre_update_td_error`),
   while chapter 5 captures the old value into a local variable **before**
   calling `write`, and appends `abs(sum_rewards - value_old)` using that
   captured value -- a genuine PRE-update TD error, a different formula.
   The new tests pin ch5's actual (pre-update) behavior and explicitly
   flag this so `chapter-converter` does not "fix" ch5 to match ch3's
   formula on the mistaken belief they were meant to be identical.

4. **`ActionSplittingMc` value equality**: Java's `ActionSplittingMc`
   has no `equals`/`hashCode` override (unlike `StateSplittingMc`, which
   correctly delegates to its wrapped `StateGrid`) -- meaning two
   separately-constructed instances wrapping the same `ActionGrid` are
   NOT equal in Java (identity equality only). This is almost certainly
   an oversight (nothing in ch5 relies on it, and it would make
   `ActionSplittingMc` unusable in any equality-based comparison, which
   several of my adapter round-trip tests need). Tests here assume the
   Python translation gives `ActionSplittingMc` ordinary value equality
   (mirroring `StateSplittingMc`'s pattern) -- flagged as a deliberate
   deviation from a likely-unintentional Java gap, not a literal-bug
   reproduction.

5. **Dice heat-map plotting API**: rather than mandating a literal port
   of Java's intermediate `StateMemoryDice` projection step (used only
   to feed `ValueMemoryMcPlotter`, a generic Java charting class this
   codebase has no equivalent of), the plotting spec in `test_plotting.py`
   has `heat_map_dice.get_value_grid(state_action_memory, action, ...)`
   read directly from the state-action memory, applying
   `StateDice.is_valid()` filtering inline. This satisfies the same
   observable plot meaning without requiring `StateMemoryDice` to exist
   as production code -- `chapter-converter` may still implement it
   internally if convenient (e.g. to also mirror ch5-analysis.md's
   suggested file list), but nothing in these tests requires it as a
   separate public module.

6. **Error-chart x-axis label differs by runner, not a typo to unify**:
   Java's dice runner labels its (single-series) error chart's x-axis
   "Fit"; the MC-vs-TD comparison runner labels its (two-series) chart's
   x-axis "Iteration". Both are pinned exactly as-is in
   `test_plotting.py` (`plot_error_vs_iteration` defaults to "Fit",
   `plot_mc_vs_td_error` uses "Iteration").

7. **`MemoryWalk.DEFAULT_VALUE` / `StateActionMemoryDice.
   DEFAULT_VALUE_MEAN`/`DEFAULT_VALUE_STD`**: tests import these as
   module-level constants (`from ...memory_walk import DEFAULT_VALUE`)
   rather than class attributes, matching this codebase's existing
   constant-exposure convention (e.g. `logarithmic_decay.SMALL`).

## Runner coverage

All 3 Java runners under `src/run/java/ch5` have a corresponding
`run/ch5/*.py` module specified via the smoke tests, each requiring an
overridable, small-workload `main(...)` (book-scale Java defaults:
walk 10,000 iterations, dice 10,000 iterations, splitting-comparison MC
20,000 iterations / TD 10,000 fits -- all hard-coded in Java factories/
constants, so per this agent's spec the Python runners MUST expose these
as overridable keyword parameters; this is a deliberate translation
requirement, not a guess). Return-value contracts are specified in each
test file's docstring since Java's runners are `void main` with side
effects only.

## Plotting coverage

All three chapter-5 plot types have dedicated spec tests in
`test_plotting.py`: walk's single-row value strip, dice's two per-action
heat maps, and both the single-series and two-series (MC-vs-TD) smoothed
error-vs-iteration line charts. Per CLAUDE.md, these test the Java plots'
*meaning* (data correspondence, labels, legend text, non-crashing render)
rather than literally porting the `+/-100` cell-indexing trick Java uses
purely for visual framing (see ch5-analysis.md section 8; documented
inline in the test file's docstring).

## Core coverage

`core.gadget.math.MovingAverage` is the only new shared core dependency
this chapter needs (per ch5-analysis.md section 4); it is covered
exhaustively in `tests/core/gadget/math/test_moving_average.py`. All
other core dependencies (`LogarithmicDecay`, `Counter`, `NormalSampler`,
`core.gridrl.*`) are already translated and already tested; no changes
needed there, and ch5's new tests reuse them directly (e.g.
`test_evaluator_settings.py` cross-checks `get_decaying_learning_rate()`
against `LogarithmicDecay.of(...)` directly).

## Unresolved ambiguities

* **`EpisodeGenerator`'s lack of a step cap** (ch5-analysis.md section
  6/10) is not tested here beyond confirming normal termination works --
  deliberately not testing the "hangs forever" case, since doing so would
  require an intentionally-hanging fixture. This is a latent risk only if
  a future chapter reuses `EpisodeGenerator` with a non-terminating
  policy/environment pair; not a chapter-5 bug to address now (Java has
  no guard either).
* **`RunnerPolicyEvaluationDice`'s Java heat-map save path bug**
  (`ConfigFactory.pathPicsConfig().ch9()` instead of `.ch5()`) is not
  applicable to Python at all (no per-chapter file-save-path config
  exists in this codebase, per ch3/ch4 precedent) -- not tested, simply
  inapplicable.
* **Whether `chapter-converter` implements `StateActionMcI`/`StateMcI`/
  `ActionMcI`/`EnvironmentMcI`/`PolicyMcI`/`StartStateSupplierI`/
  `StateMemoryMcI`/`StateActionMemoryMcI` as `typing.Protocol`s at all**
  is left open -- no test imports these Protocol modules directly (all
  domain-level tests use plain duck-typed fakes, e.g. states as bare
  Python strings), consistent with ch5-analysis.md section 2's own
  suggestion that they "likely don't need a literal Python equivalent."
  If `chapter-converter` does add them for documentation/type-checking
  purposes, no test here constrains their exact shape.
