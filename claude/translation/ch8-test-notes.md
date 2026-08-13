# Chapter 8 Test Notes (python-test-writer)

Tests only. No production Python code (`src/`, `run/`) was created or
modified. All 19 new test files under `tests/chapters/ch8/` were verified
to compile (`py_compile`) and to fail collection ONLY with
`ModuleNotFoundError: No module named 'src.chapters.ch8'` (via
`pytest --collect-only`) -- i.e. every test is import-ready and waiting on
`core-converter`/`chapter-converter`. `test_runner_smoke.py`'s 4 tests
collect successfully (they import `run.ch8.runner_trainer_parking` lazily
inside each test body via `importlib`) but will error at execution time
until the runner exists.

## Files created

```
tests/chapters/ch8/__init__.py
tests/chapters/ch8/test_state_parking.py
tests/chapters/ch8/test_fee_enum.py
tests/chapters/ch8/test_action_parking.py
tests/chapters/ch8/test_start_state_supplier.py
tests/chapters/ch8/test_parking_parameters.py
tests/chapters/ch8/test_parking_parameters_factory.py
tests/chapters/ch8/test_environment_parking.py
tests/chapters/ch8/test_agent_parking_parameters_factory.py
tests/chapters/ch8/test_agent_memory.py
tests/chapters/ch8/test_experience_parking.py
tests/chapters/ch8/test_agent_parking.py
tests/chapters/ch8/test_training_stats.py
tests/chapters/ch8/test_trainer_parameters_factory.py
tests/chapters/ch8/test_trainer_dep_factory.py
tests/chapters/ch8/test_trainer_parking.py
tests/chapters/ch8/test_recorder_trainer_parking.py
tests/chapters/ch8/test_plotting.py
tests/chapters/ch8/test_correct_policy_when_trained.py
tests/chapters/ch8/test_runner_smoke.py
```

## Java tests translated

* `TestStateParking.java` -> `test_state_parking.py` (`of_start`/`of`
  construction, `ZERO_STEPS==0`) + the chapter's central property tested
  explicitly and from several angles: equal `(n_occupied, fee)` with
  different `n_steps` compare equal, hash the same, and collapse to one
  dict slot. `testToString`'s exact literal Java string was NOT ported
  (see "Interface assumptions" below) -- replaced with a behavior-only
  check that `str()` doesn't depend on `n_steps`.
* `TestFeeEnum.java` -> `test_fee_enum.py` (all 4 cases, using
  `FeeEnum.value` as the Python ordinal equivalent) + `all_fees()`
  ordering and a `random()` membership check.
* `TestStartStateSupplierEnum.java` -> `test_start_state_supplier.py`
  (`ofDefined` round-trip, `RANDOMOCCUP_RANDOMFEE`'s inclusive
  `[0, n_spots]` range -- including an explicit both-endpoints-reachable
  check, `ZEROOCCUP_RANDOMFEE`'s always-zero occupancy). **Not** ported:
  `testOf_InvalidEnum` (`DEFINED.of(...)` throwing) -- see "Interface
  assumptions" below for why this doesn't apply to the redesigned API.
* `TestEnvironmentParking.java` -> `test_environment_parking.py` (all 7
  cases, preserving Java's stochastic-membership testing style and
  100-iteration counts per ch8-analysis.md section 7's explicit
  guidance) + `n_steps` increments by exactly 1, and two new
  deterministic tests for the chapter's trickiest environment behaviors
  (pre-transition-state semantics for `is_terminal` and reward timing --
  see "Additional tests" below).
* `TestAgentMemory.java` -> `test_agent_memory.py` (`read_action_values`
  size, `value()` on empty memory, `fit` changes stored value + returns
  nonzero error, write/read round-trip, unknown-key default,
  `AgentMemoryFactory`-backed hashing count/value checks) +
  **`noDuplicateStateActionObjectsInMemory`** ("Tricky one" / "A very
  important test" in the Java source) ported as
  `test_no_duplicate_state_action_objects_in_memory`, strengthened with a
  companion test confirming the SECOND write's value is the one that
  survives (not just that the count stays at 1), plus a new test pinning
  `fit`'s clip-vs-return-unclipped contract explicitly.
* `TestAgentParking.java` -> `test_agent_parking.py` (`choose_action`
  with exploration returns a valid action; `choose_action_no_exploration`
  against mocked memory always prefers `ACCEPT`; `fit_memory` on a fresh
  experience with positive reward leaves `Q > 0`) + several new tests
  covering the differential-Sarsa target formula exactly by hand, the
  next-state-action bootstrap (vs. current-state-action, a classic
  translation error), the argmax tie-break, and `prob_random=0.0` never
  exploring.
* `TestCorrectPolicyWhenTrained.java` -> `test_correct_policy_when_trained.py`
  -- ported FAITHFULLY as a slow, full `for_running()`-scale (100,000
  steps x2) regression test, per ch8-analysis.md section 7's explicit
  instruction not to shrink `max_steps`. Both fee-2 and fee-3 expected
  action tables ported verbatim (8 `pytest.mark.parametrize` cases each,
  replacing Java's `@CsvSource`), using module-scoped fixtures to train
  each agent exactly once (mirroring Java's `@BeforeAll`).

## Additional tests added (beyond direct Java ports)

* `test_action_parking.py` -- entirely new (no Java test file exists).
  Pins `ActionParking` ordinals (`REJECT=0`, `ACCEPT=1`, matching Java's
  declaration order) since `AgentMemoryFactory`'s mocked-value fixture
  math and the argmax tie-break both depend on this.
* `test_parking_parameters.py` -- entirely new. Pins the stochastic
  arrival/departure gates at their `prob=0.0`/`1.0` extremes (fully
  deterministic, no flakiness) and, most importantly, the
  `is_max_steps_exceeded` boundary at exactly `n_steps == max_steps`
  (inclusive `>=`) -- the root cause of the chapter's documented
  `max_steps + 1` off-by-one loop length.
* `test_parking_parameters_factory.py` / `test_agent_parking_parameters_factory.py`
  -- entirely new. Pin every value `forTest`/`forRunning` set or changed,
  including the `gamma=0.99` (test) vs. `gamma=1.0` (running,
  undiscounted -- required for the differential-Sarsa identity to be
  exact) distinction ch8-analysis.md section 1 calls out.
* `test_environment_parking.py` additional cases:
  `test_is_terminal_uses_the_pre_transition_states_step_count` (asserts
  the terminal flag at `n_steps` 4/5/6 against a fixed `max_steps=5`) and
  `test_reward_uses_the_fee_attached_to_the_pre_transition_state` (uses
  `prob_arriving=1.0` + a huge `n_spots` so `is_park` is always `True`
  from a FIXED pre-transition state, re-stepped 20 times; the reward must
  always equal that fixed state's fee value even though `state_new.fee`
  is independently redrawn every call -- directly catches a
  "reads the wrong fee" translation error that a `prob_arriving=0` test
  alone cannot, since that variant never produces `is_park=True` at all).
* `test_experience_parking.py` -- entirely new. Pins `delta_reward()`'s
  sign and operand order (`reward - reward_average`, not the reverse),
  including a negative-delta case.
* `test_training_stats.py` -- entirely new. Pins that `reward_average()`
  is an ACCUMULATING SUM of per-step increments (not a mean, not reset
  between calls, and can go negative), that `reward_sum()` is a plain
  cumulative sum, and that `mean_n_occup()` is a genuine
  expanding-window mean (not a fixed-size moving window) -- three
  superficially similar but algorithmically different aggregates
  (ch8-analysis.md section 2).
* `test_trainer_parameters_factory.py` -- entirely new. Pins the
  chapter's "two-timescale" structure directly and countably: exactly one
  of the three `LogarithmicDecay`-backed start/end pairs actually decays
  (`learning_rate_reward_average_start_end`, 10x); the other two
  (`learning_rate_action_value_start_end`, `prob_random_action_start_end`)
  are constant (`start == end`).
* `test_trainer_dep_factory.py` -- entirely new. Pins that all three
  decay schedules share `time_end == env_par.max_steps`, and that every
  `TrainerDependenciesParking` pass-through method
  (`prob_random`/`learning_rate`/`learning_rate_avg_reward`) delegates to
  its respective `LogarithmicDecay.calc_out` unchanged.
* `test_trainer_parking.py` -- the most important new file, entirely new
  (no Java test exercises `TrainerParking.train()`'s step-by-step
  mechanics in isolation; only end-to-end via
  `TestCorrectPolicyWhenTrained`, whose policy-table assertions cannot
  distinguish a correctly-sequenced trainer from a subtly-wrong one that
  happens to still converge). Directly encodes all five sequencing points
  from ch8-analysis.md section 6 using fake `Agent`/`Environment` doubles
  wired into `TrainerDependenciesParking` (full determinism, nothing left
  to real-component arithmetic which is separately covered elsewhere):
  1. the on-policy next action reuses the SAME `prob_random(t)` computed
     for the current step, not a freshly recomputed
     `prob_random(t+1)`;
  2. `ExperienceParking.reward_average` is read BEFORE this step's own
     `stats.update(...)`, while the RECORDED
     `MeasuresParkingTraining.reward_average` is read AFTER it -- the TD
     target and the plotted curve intentionally see different
     "as-of" points for the same running estimate;
  3. `dar = learning_rate_avg_reward(t) * td_error` uses the exact
     unclipped `td_error` `fit_memory` returned for that same step, and
     the same `t`;
  4. loop termination executes the terminal step FULLY before exiting
     (do-while semantics), verified both via fakes (exact call count) and
     via REAL `EnvironmentParking`/`ParkingParameters` with
     `prob_arriving=prob_departing=0.0` (fully deterministic), asserting
     `len(recorder.measures_list) == max_steps + 1` exactly.
* `test_recorder_trainer_parking.py` -- entirely new. Pins
  `RecorderTrainerParking.trajectory()`'s per-measure field mapping and
  `MeasuresParkingTrainingEnum`'s descriptions.
* `test_plotting.py` -- see "Plotting coverage" below.
* `test_runner_smoke.py` -- see "Runner coverage" below.

## Runner coverage

`run.ch8.runner_trainer_parking.main(max_steps=100_000, fee_charging=2.0,
show=False) -> (dependencies, trainer, axes)`. Per this agent's spec and
CLAUDE.md ("Runner smoke tests should use small workloads where
practical"), and because ch8-analysis.md section 10 notes this chapter
has NO lightweight `TrainerParametersFactory.forTest()` counterpart at
all (every Java test needing trainer parameters uses `forRunning()`),
this Python port's `main(...)` is specified to accept a `max_steps`
override so the runner smoke test can exercise a `max_steps=200` workload
instead of the 100,000-step book-scale run -- exercised separately, at
full scale, by `test_correct_policy_when_trained.py`. `test_runner_smoke.py`
verifies: the runner imports; a small workload trains
(`max_steps + 1` recorded steps, per the documented off-by-one); the
memory gets populated; exactly 5 axes are produced (training-evolution
REWARD_AVG + NOCCUP_AVG, action heat map, value heat map, accept-advantage
curve); and `fee_charging` is respected end-to-end into
`dependencies.environment.parameters`.

If `chapter-converter` finds a `max_steps`-overridable `main(...)`
impractical for some reason (e.g. because the runner is meant to hard-code
book-scale parameters exactly like the Java source), that should be
documented explicitly in whatever conversion-notes file follows this one,
per this agent's spec ("If the runner is difficult to test because
parameters are hard-coded, document this rather than altering production
code") -- I did not alter or invent a workaround; I designed the
CONTRACT this way because it is the only way to get a genuine smoke test
that doesn't take minutes to run twice per `fee_charging` value.

## Plotting coverage

`test_plotting.py` covers all three new chapter-8 plotting units:

* `error_band_plotter_parking.plot_error_band_parking(recorder, measure,
  n_windows=N_WINDOWS_FILTERING, ax=None) -> Axes` -- raises `ValueError`
  on an empty recorder; x-label `"Step"` (hardcoded, per Java's
  `X_LABEL`, not derived from the `STEP` enum member's description);
  y-label == the measure's description; **one plotted point per
  ORIGINAL data point** (moving-average filtering preserves input
  length, unlike the bucketed mean/std windowing used by
  `chapters.ch4.plotting.progress_measures_plotter` elsewhere in the
  codebase -- ch8-analysis.md section 8's explicit distinction).
* `error_band_plotter_parking.plot_train_evolution(trainer, ax=None) ->
  list[Axes]` (the `TrainerPlotter.plotTrainEvolution` equivalent, folded
  into the same module rather than a separate file since section 9 didn't
  name one explicitly -- see "Interface assumptions") -- confirms only
  REWARD_AVG and NOCCUP_AVG are plotted, never RETURN or STEP, per
  ch8-analysis.md section 8.
* `agent_parking_memory_heat_map_plotter.plot_memory(dependencies,
  is_actions, ax=None) -> Axes` -- axis labels ("Nof. occupied" x,
  "Fee" y); renders without raising; and, importantly, **cell count ==
  n_spots x 2 fees** (excludes the fully-occupied column, per
  ch8-analysis.md section 2's documented asymmetry vs.
  `AgentMemoryFactory`'s inclusive `0..n_spots` fixture range); action
  cells contain only `"A"`/`"R"`.
* `agent_parking_memory_curve_plotter.plot_accept_advantage(dependencies,
  ax=None) -> Axes` -- one line per fee (2 lines), axis labels, and a
  **data-correspondence check**: the plotted y-values for every line must
  exactly equal `Q(ACCEPT) - Q(REJECT)` read directly from the agent's
  memory, for every occupancy 0..n_spots-1. Also confirms a legend IS
  shown -- a deliberate, documented deviation from Java (which disables
  its legend and distinguishes the two series only by line color; per
  ch8-analysis.md section 2/8's own recommendation that a Python port add
  one, since matplotlib defaults differ from XChart and an unlabeled
  two-color line chart is materially less readable without book-page
  context).

## Core coverage

No new `tests/core/` files. Every core dependency chapter 8 needs
(`LogarithmicDecay`, `clip`, `Counter`, `MovingAverage`) already exists
in `src/core/` and is exercised indirectly through the ch8 tests above
(confirmed by direct reading of each file, matching ch8-analysis.md
section 4's "already translated, reuse directly" findings). Per
ch8-analysis.md section 4, `CpuTimer` and `Accumulator` were judged NOT
worth porting to `core/` for this chapter (timers are diagnostic-only;
`TrainingStats`'s running sums are trivial plain-`float` bookkeeping) --
this test suite's `TrainerDependenciesParking` accordingly has NO `timer`
field, and `TrainingStats` is specified as a self-contained
`chapters/ch8`-local class with plain running-sum/count fields rather
than wrapping a promoted `core.gadget.math.Accumulator`.

## Interface assumptions made (for chapter-converter/core-converter)

These are commitments this test suite makes about the not-yet-written
production code, beyond what ch8-analysis.md section 9 already lists by
file path. Naming otherwise follows section 9 exactly (snake_case module
paths matching the Java package split one-for-one).

* **`StateParking`** is a `@dataclass(frozen=True)` with
  `n_steps: int = field(default=0, compare=False)` (module constant
  `ZERO_STEPS = 0` in the same module) -- equality/hash are generated
  automatically from only the `compare=True` fields (`n_occupied`,
  `fee`), which is the whole point (ch8-analysis.md section 6). This
  means `StateParking` needs an explicit `__str__`/`__repr__` override to
  satisfy `test_str_does_not_depend_on_n_steps` -- the dataclass-generated
  default `__repr__` includes ALL fields regardless of `compare=False`,
  so a bare `@dataclass(frozen=True)` with no custom `__str__` would fail
  that one test even though equality/hashing (the behaviorally load-bearing
  part) would already be correct. Flagged explicitly since it's easy to
  assume `compare=False` alone is sufficient.
* **`ActionParking`**/**`FeeEnum`** are standard Python `Enum`s (not a
  Java-style tuple-of-getters class). `ActionParking` carries
  `ordinal`/`symbol`/`letter` as per-member attributes set via
  `__init__` on a `(ordinal, symbol, letter)` tuple value, mirroring the
  existing `ActionGrid` convention in `src/core/gridrl/action_grid.py`.
  `FeeEnum` uses its own `.value` (0/1, matching Java's ordinals
  directly) rather than a separate `ordinal` attribute, since a plain
  2-member value-only enum has no other payload to bundle it with.
* **`AgentMemory.read` is a SINGLE-argument method** (`read(sa:
  StateActionParking) -> float`), not Java's two-overload
  `read(StateActionParking)` / `read(StateParking, ActionParking)`.
  Python has no method overloading; call sites needing the two-argument
  form construct the key explicitly via `StateActionParking.of(state,
  action)` first. Documented directly in `test_agent_memory.py`'s module
  docstring.
* **`start_state_supplier` is three plain functions**
  (`of_defined(n_occup, fee)`, `zero_occup_random_fee(parameters)`,
  `random_occup_random_fee(parameters)`, each returning a zero-argument
  `Callable[[], StateParking]`), not a 3-member Java-style enum with a
  throwing "wrong method for this variant" case. This is the more
  strongly recommended of ch8-analysis.md section 4/9's two suggested
  options ("a plain `Callable[[], StateParking]` type alias is likely
  preferable"), not an ad hoc deviation -- but it does mean
  `TestStartStateSupplierEnum.testOf_InvalidEnum` (the
  `IllegalArgumentException` case) has no Python equivalent to port: there
  is no longer a "wrong method called on this variant" case to throw for,
  since each function only knows how to do the one thing it's for.
* **`MeasuresParkingTrainingEnum.EPISODE` renamed to `STEP`** (description
  also changed from `"Episode"` to `"Step"`) -- ch8-analysis.md section 10
  itself recommends this naming correction (the member maps `pm.step`,
  and this task has no episodes at all), and notes it is never actually
  plotted by the runner regardless of its name. A pure rename, not a
  behavior change.
* **`error_band_plotter_parking.py` holds both the per-measure error-band
  plot AND a `plot_train_evolution(trainer) -> list[Axes]` convenience
  function** (the `TrainerPlotter.plotTrainEvolution` equivalent) rather
  than a separate `trainer_plotter.py` file -- section 9's suggested file
  list didn't name a dedicated file for this, and it is a two-line
  wrapper around `plot_error_band_parking` for the two specific measures
  the runner needs, not independent logic worth its own module.
* **Runner `main(...)` returns `(dependencies, trainer, axes)`**,
  accepts `max_steps`/`fee_charging`/`show` as overridable keyword
  arguments, following the ch4/ch6/ch7 `main(...)` return-contract
  precedent.
* **`TrainerDependenciesParking`/`EnvironmentParking` expose their
  `agent`/`environment`/`parameters` as plain public attributes** (not
  Java's `@Getter` methods), per CLAUDE.md's "avoid unnecessary ...
  getters" -- e.g. `dependencies.environment.parameters.n_spots`, not
  `dependencies.environment().getParameters().nSpots()`.

## Unresolved ambiguities

* Whether `test_correct_policy_when_trained.py`'s two 100,000-step
  full-scale trainings (module-scoped fixtures) will run acceptably fast
  in pure Python is genuinely unknown until `chapter-converter` produces
  an implementation -- Java's JIT-compiled loop and this test's Python
  equivalent are not directly comparable performance-wise. I did NOT
  shrink `max_steps` to compensate, per explicit instruction, but flagging
  for `python-reviewer`/whoever runs the full suite that this file may be
  worth excluding from a fast default `pytest` invocation (e.g. via `-k`
  or a marker) if it turns out to take minutes rather than seconds -- that
  is a test-running-workflow decision, not a reason to weaken the test
  itself.
* `test_agent_parking.py`'s `test_choose_action_no_exploration_breaks_ties_in_favor_of_accept`
  pins Java's genuinely-unspecified argmax tie-break behavior (section 10)
  to `ACCEPT`, assuming `chapter-converter` implements
  `choose_action_no_exploration` via something equivalent to
  `max(action_values.items(), key=...)` over a dict built in
  `ActionParking.all_actions()` order (`[ACCEPT, REJECT]`), where
  Python's `max` keeps the FIRST maximal element on an exact tie. If
  `chapter-converter` instead builds the values dict in a different
  member order, or uses a tie-breaking strategy that prefers the LAST
  maximal element, this one test would need revisiting -- not a sign the
  implementation is wrong per se, since Java left this genuinely
  unspecified, but a concrete behavior this Python port chooses to pin.
* `probChargingRequest`'s dead/unused status (ch8-analysis.md section 2)
  was preserved as a `ParkingParameters` field for structural fidelity
  (tested in `test_parking_parameters_factory.py`) but is never read by
  any test's logic beyond confirming it round-trips through the factory
  -- consistent with it being genuinely unused, per the analysis.
