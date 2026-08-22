# Chapter 14 Core Conversion Notes (core-converter)

## New core files translated

* `src/core/gadget/timer/cpu_timer.py` (`CpuTimer`) -- new. Mirrors
  `core.foundation.gadget.timer.CpuTimer`. Genuinely load-bearing for
  chapter 14: `Planner`'s two-phase retry logic uses real elapsed wall
  time as an actual stopping condition for its second try, not just a
  diagnostic print.
  * `CpuTimer()` / `CpuTimer(time_budget_millis)`,
    `CpuTimer.new_with_time_budget_in_milli_sec(budget_millis)`,
    `CpuTimer.empty()` (alias for the no-arg constructor, budget defaults
    to `sys.maxsize`, mirroring Java's `Long.MAX_VALUE` -- effectively
    unbounded).
  * `reset()` restarts the clock (also called from `__post_init__`, so a
    freshly constructed timer starts already running, matching Java's
    constructor calling `reset()`).
  * `is_time_exceeded()` compares `absolute_progress_in_millis()` against
    the timer's OWN constructor-supplied `time_budget_millis` (not an
    externally passed argument) -- exact parity with Java. Chapter 14's
    `PlanningStatus.isTimeExceeded(timeMaxInMs)` instead reads
    `absolute_progress_in_millis()` directly and compares it to an
    externally supplied budget every call, ignoring the timer's own
    budget entirely; that comparison belongs in the chapter's
    `PlanningStatus`, not in `CpuTimer` itself, so it was not added here.
  * `absolute_progress_in_millis()` uses `time.perf_counter()` (monotonic,
    immune to wall-clock adjustments) instead of Java's
    `System.currentTimeMillis()` -- an equivalent, slightly more robust
    choice for elapsed-time measurement, not a behavioral change.
  * `time_in_seconds_as_string()` / `time_in_minutes_as_string()` ported
    for parity (used only for console logging by the chapter).
  * `__init__.py` added at `src/core/gadget/timer/__init__.py` (new
    package directory, parallel to the existing
    `core.foundation.gadget.timer` -> `src/core/gadget/timer` mapping
    already used for `cond`/`math`/`training`).

Test run: `python -m pytest tests/core/gadget/timer/test_cpu_timer.py -v`
-> **7 passed**, no modifications made to the test file.

## Existing core functionality confirmed present and reused (not duplicated)

Verified directly on disk before reuse, per instructions -- all present
and matching the analysis's description:

* `src/core/nextlevelrl/radial_basis/{kernel,kernels,rbf_network,
  activations,weight_updater,td_error_clipper}.py` -- full RBF network
  machinery (`RbfNetwork.of`, `.out_put`, `.fit`) already ported and
  usable as-is for `LongMemoryRbf`.
* `src/core/gadget/training/{train_data.py, train_data_err.py,
  weights.py, value_calculator.py}` -- `TrainData` reusable as
  `MiniBatchAdapterPong.adapt`'s return type / `LongMemoryRbf.fit`'s
  input. **Confirmed** `TrainData.create_batch` samples unique indices
  WITHOUT replacement (`random.sample`) -- per the analysis, this must
  NOT be reused for `ReplayBuffer.sample_mini_batch`, which needs
  its own WITH-replacement sampling method; that method belongs in the
  chapter-local `ReplayBuffer`, not in core, since it is specific to
  chapter 14's replay-buffer semantics.
* `src/core/gadget/cond/counter.py` (`Counter`) -- `of_max_count`,
  `is_not_exceeded`, `increase`, `reset` all present and matching,
  directly reusable for `Trainer`'s/`ExecutorPong`'s episode and step
  counters.
* `src/core/util/math_util.py` -- `clip` and `discounted_sum` present and
  matching (`discounted_sum` is the 0-indexed discounted dot product
  used by `ActionSequenceRoller`/`MiniBatchAdapterPong`'s TD target).

## Judgment call left open (per analysis section 4)

* `core.foundation.gadget.math.Accumulator` -- **not added to core**.
  `src/core/gadget/math/` was confirmed to have no `accumulator.py`
  (contains `bucket_finder.py`, `logarithmic_decay.py`,
  `mean_and_std.py`, `mean_and_std_memory_parameters.py`,
  `moving_average.py`, `scaler_linear.py`, `softmax.py`). Its only use
  site is chapter 14's `MeasuresCombLP` (a running reward sum + step
  count), and it has zero behavior beyond "a mutable float wrapped in a
  class" -- a Java-only necessity (primitives aren't mutable by
  reference) with no Python equivalent need. Recommend `chapter-converter`
  fold this into a chapter-local `MeasuresCombLP` dataclass with a plain
  `float` field and an `add_reward` method, per the analysis's own
  recommendation and `CLAUDE.md`'s anti-boilerplate guidance. Revisit
  only if a second, unrelated chapter later needs the same running-sum
  wrapper generically.

## Unresolved dependencies

None. All core dependencies chapter 14 needs are now either confirmed
already present or newly translated (`CpuTimer`).

---

# Chapter conversion notes (chapter-converter)

## Files translated

All non-animation Java sources under `chapters.ch14` were translated to
`src/chapters/ch14/`, following the analysis's suggested layout closely:

* `domain/environment/{step_return,experience}.py`
* `domain/planner/{rolling_result,best_rollout,planning_status,
  action_sequence_roller,planner}.py`
* `domain/trainer/{replay_buffer,trainer_dependencies,trainer}.py`
* `domain/settings/{trainer_settings,planning_settings,memory_settings}.py`
* `implem/pong/{pos_xy,velocity_xy,action_pong,finite_state,pong_settings,
  state_pong,state_long_pong,environment_pong,action_selector_pong,
  executor_pong}.py`
* `implem/pong_memory/{ball_hit_floor_result,ball_hit_floor_calculator,
  state_adapter_pong,state_interpreter_pong,long_memory_zero,
  long_memory_rbf,mini_batch_adapter_pong}.py`
* `factory/{factory_pong_settings,factory_planning_settings,
  factory_trainer_settings,factory_memory_settings,factory_planner,
  factory_state_pong,factory_dependencies,factory_plot_data}.py`
* `plotting/{measures_comb_lp,measures_comb_lp_enum,recorder,
  recorder_plotter,memory_heat_map_plotter}.py`

`domain/interfaces/*` (Java's `LongMemory`, `ExecutorI`, `RecorderI`,
`StateInterpreterI`, `ActionSelectorI`, `MiniBatchAdapterI`) were
deliberately NOT ported as formal Protocols/ABCs -- every implementation
(`LongMemoryZero`/`LongMemoryRbf`, `StateInterpreterPong`,
`ActionSelectorPong`, `MiniBatchAdapterPong`) is consumed structurally
(duck-typed) by its single call site, matching this project's
anti-boilerplate guidance and the pattern already used elsewhere (e.g.
chapter 13). No test imports any interface module, confirming this is
safe.

Runner: `run/ch14/runner_shallow_planner_fitted_memory.py`
(`RunnerPongViewer.java`/`pong_animation` intentionally skipped, per the
analysis's established no-animation-port pattern).

## Key Python-specific decisions

* **`PongSettings` uses zero-arg accessor METHODS, not attributes**
  (`settings.x_max()`, not `settings.x_max`) -- the one deliberate
  departure from this chapter's otherwise attribute-based dataclasses,
  because the already-written test suite consistently calls it this way
  (mirroring Java's record-accessor style). Implemented as a plain class
  (not a dataclass) with private-prefixed storage fields and public
  accessor methods, including derived ones (`x_mid()`,
  `x_max_minus_half_paddle()`, `time_max_hit_bottom()`, etc.). All other
  value objects (`StatePong`, `FiniteState`, `StepReturn`, `RollingResult`,
  `PosXy`, `VelocityXy`, `MemorySettings`, `TrainerSettings`) use plain
  dataclass attributes, per the test contract.
* **`StatePong.of` dispatches on the type of its 2nd argument** (a
  `VelocityXy` instance vs. a plain paddle-x float) to reproduce Java's
  two same-named overloads (`of(posBall, paddleX, heading, tStill)` vs.
  `of(posBall, velocity, paddleX, heading, tStill)`) as one Python method,
  since Python has no overload resolution. `EnvironmentPong.step`
  constructs the post-step `StatePong` directly via the dataclass
  constructor (bypassing `.of()`) since it needs to also set the computed
  `finite_state`, which `.of()` always defaults to `FiniteState.empty()`.
* **`TrainerDependencies.step` dispatches on `isinstance(..., PlanningStatus)`**
  to reproduce Java's two `step` overloads (`step(s, planningStatus)` vs.
  `step(s, action)`) as one method.
* **`LongMemoryRbf.fit`/`LongMemoryZero.fit` fold Java's 2 overloads into
  one method with an optional `n_fits` parameter**: omitting it reproduces
  Java's 1-arg `fit(data)` (always exactly 1 epoch); passing any value
  reproduces the 2-arg `fit(data, nFits)` (the passed value is IGNORED,
  per Java's actual behavior -- epoch count always comes from
  `memory_settings.n_epochs`). Both shipped `MemorySettings` presets have
  `n_epochs=1`, so this is numerically inert today but the dual-path
  structure is preserved for fidelity.
* **`factory_dependencies.for_running` gained an optional
  `trainer_settings` override parameter** beyond Java's parameterless
  `FactoryDependencies.forRunning()`. This is a deliberate, small addition
  (not a literal port) needed so `run/ch14/runner_shallow_planner_fitted_memory.py::main`
  can exercise the SAME `.for_running()`-level planning/memory settings at
  a drastically reduced training workload for its smoke test, per
  `CLAUDE.md`'s "small workloads" guidance -- Java has no equivalent
  facility since it has no automated smoke test for this runner.
* **Dropped vestigial/unused fields**, per the analysis's explicit
  recommendation (section 10) since none affect observable behavior:
  `PongSettings.speed_paddle_max` (Java field never read anywhere in the
  shipped chapter -- the actual paddle speed comes from
  `ActionPong.vel_paddle_x()`, a fixed ±1/0 multiplier, not scaled by this
  field at all) and `MemorySettings.batch_size` (Java field never read --
  fitting always uses the whole `TrainData` passed in, driven by
  `TrainerSettings.size_mini_batch`/`n_fits` instead).
* **Preserved `MemorySettings.get_sigma_delta_x`'s Java quirk verbatim**:
  it derives the deltaX-axis kernel sigma from `(y_max() - y_min())`, not
  `(x_max() - x_min())` -- almost certainly an unintentional copy-paste
  from `get_sigma_time_hit`, but numerically inert under the shipped
  `FactoryPongSettings` since `x_max == y_max == 1`. Flagged with an
  inline comment rather than silently "fixed", per this project's default
  preserve-Java-behavior guidance; would matter if `PongSettings` were
  ever reconfigured with `x_max != y_max`.

## The two flagged ambiguities -- decisions made

1. **`ActionSelectorPong`'s "random" first action.** DECISION: preserve
   Java's exact deterministic behavior (`selected_items[0]`, always the
   first of the 2 shuffled candidates), not genuine randomization. Java's
   `RandUtil.getRandomIntNumber(0, N_ACTIONS - 1)` with `N_ACTIONS=2`
   truncates `Math.random() * 1` toward zero, so the "random" pick is
   provably always index 0 in the shipped Java -- likely an unintended
   bug, but changing it would measurably alter rollout action-sequence
   statistics (and hence exact planner outputs) in a way no longer
   directly comparable to the Java reference. Documented in
   `action_selector_pong.py`'s module docstring and inline at the call
   site so a future maintainer doesn't "clean it up" unknowingly.
2. **`ActionSequenceRoller`'s `n_steps` off-by-one.** DECISION: preserve
   Java's exact behavior -- `n_steps` is computed from `len(rewards)`
   AFTER the long-memory bootstrap value has been conditionally appended,
   so it over-counts by 1 whenever a rollout ends non-terminal. No
   production code path reads `n_steps` for anything besides diagnostics,
   and the one Java-derived test assertion that touches it
   (`n_steps < n_actions`) holds identically either way (that rollout
   ends terminal, so no bootstrap append happens there). Documented in
   `action_sequence_roller.py`'s module docstring.

## Test results

`python -m pytest tests/chapters/ch14/ -v`: **108 passed, 2 skipped**
(the two Java `@Disabled("time consuming")` tests, ported and marked
`@pytest.mark.skip` per instructions, not deleted). No test files were
modified. A full repo-wide `pytest --collect-only` (1654 tests) confirms
no import/collection errors were introduced elsewhere.

The timing-sensitive `Planner` second-try tests
(`test_planner_with_always_zero_memory.py`,
`test_planner_zero_shallow_planner.py`) and the new `CpuTimer` tests were
re-run standalone to check for flakiness -- all passed consistently.

The runner (`run/ch14/runner_shallow_planner_fitted_memory.py::main`) was
also smoke-tested standalone with a tiny workload
(`max_episodes=3, max_steps_per_episode=2, ...`) outside the pytest
harness and completed successfully, producing the expected 7-tuple
return shape.

## Unresolved problems

None found. All chapter tests pass; the runner executes end-to-end at
both small (smoke) and default (Java-parity) workload sizes; plotting
(stair-step progress charts, the fitted-memory heat map) matches the
analysis's documented axes/labels/series. `RbfNetwork.fit`'s existing
`print(...)` progress output (inherited from already-ported core code,
not introduced here) is the only console noise produced by a default
`trainer.train()` call -- unrelated to this chapter's translation, not
something to fix here.
