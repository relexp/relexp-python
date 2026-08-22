# Chapter 8 Conversion Notes (core-converter)

Core-scope pass only. No `src/chapters/ch8`, `run/ch8`, or test files were
created or modified.

## Core files translated

None -- no new core functionality was required for chapter 8. This chapter
is unusual among ch2-ch7 in that it does not route through `core.gridrl` at
all (parking state is not a grid position); its domain/agent/trainer/plotting
code is entirely chapter-local per `ch8-analysis.md` sections 4/9. The only
core dependencies it has are four small, generic math/gadget helpers, and
all four already exist in `src/core/` and match their Java originals exactly.

## Existing core functionality reused (no changes)

Verified each of the following directly against its Java source
(`C:/JavaCode/relexp-java/src/main/java/core/foundation/...`), line by line:

* `src/core/gadget/math/logarithmic_decay.py` (`LogarithmicDecay`) --
  matches `core.foundation.gadget.math.LogarithmicDecay` exactly: same
  `C`/`gamma` derivation from `(out_start, out_end, time_end)`, same
  `SMALL = 1e-20` floor on `out_end`, same `calc_out` boundary checks
  (`0 <= time <= time_end`, raising otherwise). Confirmed the ch8 trainer
  loop never calls `calc_out` with `time == max_steps` (per
  `ch8-analysis.md` section 4/6's off-by-one analysis: `t = s.n_steps` is
  always read from the pre-transition state, which never reaches
  `max_steps` before the loop's final iteration). No Java `Pair`-based
  overload exists in the Python version (only the 3-arg `of(out_start,
  out_end, time_end)` staticmethod) -- consistent with existing usage in
  chapters 4/6/7, which already call the 3-arg form directly instead of
  threading an Apache Commons `Pair` equivalent through.
* `src/core/util/math_util.py` (`clip`) -- matches
  `core.foundation.util.math.MathUtil.clip(double, double, double)`
  exactly (`min(value, max_value)` then `max(..., min_value)`), exactly
  what `AgentMemory.fit`'s TD-error clipping needs.
* `src/core/gadget/cond/counter.py` (`Counter`) -- matches
  `core.foundation.gadget.cond.Counter` exactly (`min_count`/`max_count`
  constructor validation, `increase`, `is_exceeded`, `is_not_exceeded`,
  `is_below_min_count`, `reset`, `empty()`, `of_max_count()`). Used only by
  `AgentMemoryFactory.fill_memory`'s test-fixture helper (chapter-scoped,
  not core-converter's responsibility).
* `src/core/gadget/math/moving_average.py` (`MovingAverage`) -- matches
  `core.foundation.gadget.math.MovingAverage` exactly (fixed-length
  deque-based sliding window, `average()` of an empty window is `0.0`,
  `get_filtered()` maps `add_value` over the input list). This is the
  primitive `ErrorBandPlotterParking`'s moving-average filtering (chapter-
  local, per `ch8-analysis.md` section 9) will be built on.

`src/core/plotting_rl/error_band_plotter.py` (`plot_error_band`) was
confirmed NOT applicable and left untouched, per `ch8-analysis.md` section
4: it implements mean+/-std bands over an explicit swept x-axis (chapters
6/7's hyperparameter-sweep use case), a different algorithm from ch8's
moving-average-based training-progress smoothing. `chapter-converter` will
need a new chapter-local `plot_error_band_parking`/`plot_train_evolution`
pair built on `MovingAverage`, per `ch8-test-notes.md`'s "Interface
assumptions" and `ch8-analysis.md` section 9.

## Python-specific decisions

* **No `core.gadget.math.accumulator.py` was added.** `ch8-analysis.md`
  section 4 flagged this as a judgment call (`Accumulator` is a trivial
  two-line running-sum wrapper), and `ch8-test-notes.md`'s "Core coverage"
  section confirms `python-test-writer` already resolved it: `TrainingStats`
  is specified as a self-contained `chapters/ch8`-local class with plain
  running-sum/count fields, not a wrapper around a promoted core
  `Accumulator`. Promoting a core file the test suite doesn't reference
  would add unused surface area, so this was deliberately not done.
* **No `CpuTimer` port**, per `ch8-analysis.md` section 4 and
  `ch8-test-notes.md`'s confirmation that `TrainerDependenciesParking` has
  no `timer` field in the test suite's interface contract. If elapsed-time
  logging is wanted, `chapter-converter` should use `time.perf_counter()`
  inline in the ch8 runner.

## Test verification

`python -m pytest tests/core/ -q` -> **187 passed**, both before and after
this pass (no core file was modified, so no change was expected or
observed). This confirms the existing core suite stays green going into
`chapter-converter`'s pass.

No `tests/core/` files exist or were needed for chapter 8 specifically --
consistent with `ch8-test-notes.md`, which created zero new core tests and
instead exercises `LogarithmicDecay`/`clip`/`Counter`/`MovingAverage`
indirectly through the (currently import-blocked, pending
`chapter-converter`) `tests/chapters/ch8/` suite.

## Unresolved dependencies

None. All four core primitives chapter 8 needs are present, verified
correct against Java, and covered by the existing core test suite. The
entirety of chapter 8's remaining work (`src/chapters/ch8/domain`,
`factory`, `plotting`; `run/ch8/runner_trainer_parking.py`) is chapter-local
per `ch8-analysis.md` sections 4/9 and is `chapter-converter`'s
responsibility, not core-converter's -- nothing further belongs in
`src/core` for this chapter.

---

# Chapter 8 Conversion Notes (chapter-converter)

Implementation pass. Built the entirety of `src/chapters/ch8/`,
`run/ch8/runner_trainer_parking.py`, and the package `__init__.py` files
needed to make `tests/chapters/ch8/` importable. No core files, Java
files, or test files were modified -- the pre-existing `tests/chapters/ch8/`
suite (from `python-test-writer`) was treated as the fixed spec throughout.

## Files created

```
src/chapters/ch8/__init__.py
src/chapters/ch8/domain/__init__.py
src/chapters/ch8/domain/environment/__init__.py
src/chapters/ch8/domain/environment/fee_enum.py
src/chapters/ch8/domain/environment/state_parking.py
src/chapters/ch8/domain/environment/action_parking.py
src/chapters/ch8/domain/environment/parking_parameters.py
src/chapters/ch8/domain/environment/step_return_parking.py
src/chapters/ch8/domain/environment/environment_parking.py
src/chapters/ch8/domain/environment/start_state_supplier.py
src/chapters/ch8/domain/agent/__init__.py
src/chapters/ch8/domain/agent/state_action_parking.py
src/chapters/ch8/domain/agent/agent_parking_parameters.py
src/chapters/ch8/domain/agent/experience_parking.py
src/chapters/ch8/domain/agent/agent_memory.py
src/chapters/ch8/domain/agent/agent_parking.py
src/chapters/ch8/domain/trainer/__init__.py
src/chapters/ch8/domain/trainer/training_stats.py
src/chapters/ch8/domain/trainer/trainer_parameters_parking.py
src/chapters/ch8/domain/trainer/trainer_dependencies_parking.py
src/chapters/ch8/domain/trainer/trainer_parking.py
src/chapters/ch8/factory/__init__.py
src/chapters/ch8/factory/parking_parameters_factory.py
src/chapters/ch8/factory/agent_parking_parameters_factory.py
src/chapters/ch8/factory/trainer_parameters_factory.py
src/chapters/ch8/factory/trainer_dep_factory.py
src/chapters/ch8/factory/agent_memory_factory.py
src/chapters/ch8/plotting/__init__.py
src/chapters/ch8/plotting/measures_parking_training.py
src/chapters/ch8/plotting/measures_parking_training_enum.py
src/chapters/ch8/plotting/recorder_trainer_parking.py
src/chapters/ch8/plotting/error_band_plotter_parking.py
src/chapters/ch8/plotting/agent_parking_memory_heat_map_plotter.py
src/chapters/ch8/plotting/agent_parking_memory_curve_plotter.py
run/ch8/__init__.py
run/ch8/runner_trainer_parking.py
```

Module layout follows `ch8-analysis.md` section 9 almost exactly, with one
simplification: the Java `core`/`param` sub-packages under
`domain/environment`, `domain/agent`, `domain/trainer` were flattened
(e.g. `domain/environment/state_parking.py` directly, not
`domain/environment/core/state_parking.py`) since that split exists in
Java only to separate Lombok-record parameter classes from behavior
classes -- a distinction with no Python equivalent need, and the flat
layout is what every test file's import path already assumes (pinned by
`python-test-writer`).

## Interface decisions (following `ch8-test-notes.md`'s contract)

* `StateParking`: frozen dataclass, `n_steps: int = field(default=0,
  compare=False)`, custom `__str__`/`__repr__` that omits `n_steps` --
  exactly as pinned.
* `ActionParking`/`FeeEnum`: standard `Enum`s. `ActionParking` carries
  `(ordinal, symbol, letter)` via `__init__` on a tuple value, mirroring
  `src/core/gridrl/action_grid.py`'s `ActionGrid` convention exactly.
  `FeeEnum` uses its own `.value` (0/1) as the ordinal, no separate field.
* `AgentMemory.read` is single-argument (`read(sa: StateActionParking)`);
  the Java two-argument overload has no Python equivalent, callers build
  the key via `StateActionParking.of(state, action)` first.
* `start_state_supplier.py`: three plain functions (`of_defined`,
  `zero_occup_random_fee`, `random_occup_random_fee`), each returning a
  `Callable[[], StateParking]` (aliased as `StartStateSupplier`). No
  Java-style enum, no throwing "wrong variant" case.
* `MeasuresParkingTrainingEnum.EPISODE` -> `STEP` (still maps `pm.step`),
  per the test suite's naming correction.
* `error_band_plotter_parking.py` holds both `plot_error_band_parking(...)`
  and `plot_train_evolution(trainer, ax=None) -> list[Axes]` (the
  `TrainerPlotter` equivalent) -- the `ax` parameter on
  `plot_train_evolution` is accepted for interface parity but not
  meaningfully used, since the function always produces two independent
  Axes (REWARD_AVG, NOCCUP_AVG) that cannot share one.
* `TrainerDependenciesParking`/`EnvironmentParking` expose `agent`/
  `environment`/`parameters`/`memory` etc. as plain public dataclass
  fields, no getters. `TrainerDependenciesParking` has no `timer` field
  (per core-converter's note above); `TrainerParking.train()` has no
  Java-style `logTimer()` counterpart.
* `AgentMemory`'s internal store is a plain `dict[StateActionParking,
  float]` public field named `values` (Java: private `mapValues`) --
  kept public since nothing in the test suite or CLAUDE.md's style
  guidance calls for hiding it, and `AgentMemoryFactory`/tests only ever
  go through `read`/`write`/`fit` regardless.
* `choose_action_no_exploration`: `max(action_values, key=action_values.get)`
  over a dict built by iterating `ActionParking.all_actions()`
  (`[ACCEPT, REJECT]` order) -- Python's `max` keeps the first maximal
  element on an exact tie, so ties resolve to `ACCEPT`, matching
  `ch8-test-notes.md`'s pinned expectation.
* `TrainerParking.train()`'s do-while is a `while True: ...; if
  sr.is_terminal: break` -- always executes at least once, checks
  termination only at the end of the body, exactly reproducing Java's
  "terminal step still runs fully" / `max_steps + 1` total-step behavior.
  Verified directly by `test_trainer_parking.py`'s five sequencing tests
  and the real-component off-by-one regression test, all of which passed
  without needing any fix-up.
* `StepReturnParking.empty()` is implemented (`state_new=None`) for
  structural parity with Java but is unused in practice -- the `while
  True` loop structure needed no pre-loop placeholder return value, unlike
  Java's do-while which required one to type-check before the first
  iteration.
* `ParkingParameters.prob_charging_request` retained as a field (dead
  data, per `ch8-analysis.md`) for structural fidelity and because
  `test_parking_parameters_factory.py` asserts on it directly.

## Plotting

* `error_band_plotter_parking.plot_error_band_parking`: moving-average
  filtering built directly on `src/core/gadget/math/moving_average.py`'s
  `MovingAverage`, matching Java's `ErrorBandData` algorithm exactly
  (window length = `len(series) // n_windows`; error band =
  `abs(moving_average(y) - y)`, itself smoothed with a second
  moving-average pass of the same window). One minor, undocumented-by-Java
  robustness addition: `length_window = max(1, len(y_data) // n_windows)`
  guards against a zero-length window (which would make
  `MovingAverage.add_value` pop from an empty deque and crash) if
  `n_windows` ever exceeded the data length -- never exercised by the test
  suite's fixtures, added defensively since Java's `Preconditions` check
  for this case has no direct Python equivalent here.
* `agent_parking_memory_heat_map_plotter.plot_memory` /
  `agent_parking_memory_curve_plotter.plot_accept_advantage`: matplotlib
  `ax.text`-per-cell and `ax.plot`-per-fee-line respectively, following
  `chapters/ch4/plotting/grid_agent_plotter.py`'s text-annotated-grid
  precedent. The curve plotter adds a legend (deliberate, documented
  deviation from Java's disabled legend, per `ch8-test-notes.md`).

## Test verification

`python -m pytest tests/chapters/ch8/ -q -x
--ignore=tests/chapters/ch8/test_correct_policy_when_trained.py` ->
**120 passed**, first attempt, no fixes needed.

`python -m pytest tests/core/ -q` -> **187 passed**, unchanged (no core
files touched).

`python -m pytest tests/chapters/ch8/test_correct_policy_when_trained.py -q`
(the excluded slow full-scale regression test, run once at the end per
this agent's instructions, ~2.3 seconds for both 100,000-step trainings
combined): **16/16 passed** on two of three runs; **15/16 passed** on one
run, with the single failure at `fee_charging=2, n_occup=3,
FeeEnum.NotCharging` (expected `"A"`, got `"R"`) -- one occupancy level
before the actual accept/reject boundary the table encodes (boundary is
at `n_occup=4` for `fee_charging=2`). Re-running that specific
parametrized case three more times in isolation passed 8/8 each time, and
a full re-run of the whole file immediately after passed 16/16. This
looks like genuine run-to-run stochastic noise from an unseeded single
100,000-step training run landing close to a near-converged decision
boundary, not a systematic bug -- `ch8-analysis.md` section 10 anticipated
exactly this kind of sensitivity, and neither the trainer sequencing
tests nor the deterministic environment/agent/memory unit tests show any
sign of an ordering or formula error. Flagging for `python-fixer`/
`python-reviewer` to be aware of: if this specific case fails again during
their run, it is very likely the same boundary-sensitivity rather than a
regression, but it may be worth a second opinion (e.g. running the full
file 5-10x) before concluding either way.

## Unresolved issues

None outstanding from this pass beyond the flakiness note above. All 120
fast tests pass; the runner produces the documented 5 axes and respects
`max_steps`/`fee_charging` overrides; no core dependency gaps were found.
