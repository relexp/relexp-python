# Chapter 14 Test Notes (python-test-writer)

Production Python code for chapter 14 does not exist yet (chapter-converter
has not run). Every test file below is written against the intended
module paths/APIs described in `ch14-analysis.md` section 9 and is
therefore EXPECTED to fail/error on collection or import right now -- this
was verified directly (`pytest --collect-only` on `tests/chapters/ch14`
and `tests/core/gadget/timer` produces 19 `ModuleNotFoundError` collection
errors, all pointing at the not-yet-created `src.chapters.ch14` /
`src.core.gadget.timer` packages, and 0 test-writer-side syntax/fixture
errors). This is normal at this stage, not a bug in these tests.

## Java tests translated

All 13 non-animation Java test files under
`C:/JavaCode/relexp-java/src/test/java/chapters/ch14/` were inspected and
translated:

| Java file | Python file |
|---|---|
| `TestFiniteState.java` | `tests/chapters/ch14/test_finite_state.py` |
| `TestEnvironmentPong1.java` + `TestEnvironmentPong2.java` | `tests/chapters/ch14/test_environment_pong.py` (merged, per analysis section 9) |
| `TestStatePong.java` | `tests/chapters/ch14/test_state_pong.py` |
| `TestActionSelectorPong.java` | `tests/chapters/ch14/test_action_selector_pong.py` |
| `TestActionSequenceRollerPong.java` | `tests/chapters/ch14/test_action_sequence_roller_pong.py` |
| `TestTimeToHitFloorCalculator.java` | `tests/chapters/ch14/test_time_to_hit_floor_calculator.py` |
| `TestLongMemoryRbf.java` | `tests/chapters/ch14/test_long_memory_rbf.py` |
| `TestMiniBatchAdapterPong.java` | `tests/chapters/ch14/test_mini_batch_adapter_pong.py` |
| `TestPlannerWithAlwaysZeroMemory.java` | `tests/chapters/ch14/test_planner_with_always_zero_memory.py` |
| `TestPlannerZeroShallowPlanner.java` | `tests/chapters/ch14/test_planner_zero_shallow_planner.py` |
| `TestRecorder.java` | `tests/chapters/ch14/test_recorder.py` |
| `TestReplayBuffer.java` | `tests/chapters/ch14/test_replay_buffer.py` |
| `TestTrainer.java` | `tests/chapters/ch14/test_trainer.py` |

Both Java `@Disabled("time consuming"/"Time consuming")` tests were
ported and marked `@pytest.mark.skip(reason="time consuming...")`, not
deleted, per the agent spec:

* `TestLongMemoryRbf.testFitUsingBuffer_AllStatesToFunction` ->
  `test_long_memory_rbf.py::test_fit_using_buffer_all_states_to_function`.
* `TestTrainer.givenTrainer_whenTrain_thenCorrectMemValueForDoomedState` ->
  `test_trainer.py::test_given_trainer_when_train_then_correct_mem_value_for_doomed_state`.

Java's `TestLongMemoryRbf.testFit_AllStatesToFunction` (10,000 iterations
but NOT `@Disabled` in Java) was kept as a normal, non-skipped test, per
the analysis section 7 note that it's the one worth reproducing.

## Additional tests added

* `test_state_adapter_pong.py` (NEW) -- pins the `(timeHit, deltaX)`
  input-ordering and the `abs(deltaX)` direction-agnostic behavior of
  `StateAdapterPong`, flagged in analysis section 2/6 as an easy, silent,
  high-consequence translation error (a swapped axis order would let a
  trained RBF network silently learn the wrong function). No standalone
  Java test exists for this class.
* `test_long_memory_zero.py` (NEW) -- `LongMemoryZero`'s read-always-zero
  and fit/write-always-raise contract, not otherwise directly tested in
  Java.
* `test_mini_batch_adapter_pong.py` gained 3 NEW RL-correctness tests
  beyond the ported Java cases, using a duck-typed `_ConstantMemory` test
  double so a non-zero bootstrap value is actually observable (the
  ported Java-derived tests all use a freshly-initialized/zero memory,
  which would silently hide a "used current state instead of next state"
  or "included bootstrap term for a terminal transition" bug since the
  bootstrap term is always 0 either way):
  - terminal transitions must NOT include the bootstrap term (value ==
    reward exactly);
  - non-terminal transitions must bootstrap off `state_new`, not `state`;
  - the adapted input row must derive from `state` (pre-transition), not
    `state_new`.
* `test_trainer.py` gained 5 NEW small-workload tests (Java ships zero
  active `Trainer` coverage besides the disabled test) using a
  deliberately tiny hand-built `TrainerSettings`
  (`max_episodes=5, max_steps_per_episode=2, max_size_replay_buffer=50`)
  satisfying `TrainerDependencies.validate()`'s precondition: recorder
  length bounds, finite reward/step trajectories, step-count cap
  respected, non-empty replay buffer after training, and a "memory
  actually changed after training" smoke check (probing 3 fixed states
  before/after `train()`).
* `tests/core/gadget/timer/test_cpu_timer.py` (NEW) -- the newly-required
  `CpuTimer` core dependency (analysis section 4: genuinely load-bearing
  this chapter, unlike chapters 12/13 where it would be log-only, since
  `Planner`'s second-try retry logic uses real wall-clock elapsed time as
  an actual stopping condition). Generous timing margins used throughout
  per analysis section 10's flakiness warning.

## Plotting coverage

* `test_recorder_plotter.py` (NEW) -- stair-step progress charts
  (N. steps / Return): correct axis labels, no legend, and plotted data
  matches the recorder's trajectory (see "unresolved ambiguities" below
  for the one deliberately loose assertion in this file).
* `test_factory_plot_data.py` (NEW) -- `FactoryPlotData`'s grid/axis data,
  including an explicit pin of the `data[row=timeHit][col=deltaX]`
  indexing convention (swapping this would silently transpose the heat
  map).
* `test_memory_heat_map_plotter.py` (NEW) -- the fitted-memory heat map:
  axis labels ("deltaX"/"timeHit (s)"), title ("Memory values"), and
  that the plotted `pcolormesh` data matches `FactoryPlotData.get_grid_data`
  element-for-element. Assumes the runner delegates chart-building to a
  small testable `src/chapters/ch14/plotting/memory_heat_map_plotter.py`
  function rather than inlining it in `run/ch14/...`'s `main`, per
  CLAUDE.md's "prefer plotting functions that return axes" guidance and
  the chapter 8/11 heat-map-plotter precedent -- no Java test exists for
  this since it's built inline in the Java runner.

## Runner coverage

* `test_runner_smoke.py` (NEW) -- assumes
  `run/ch14/runner_shallow_planner_fitted_memory.py::main(...)` accepts
  small-workload keyword overrides (`max_episodes`, `max_steps_per_episode`,
  `size_mini_batch`, `n_fits`, `max_size_replay_buffer`, `n_trials`,
  `max_steps_per_trial`, `depth_executor`, `heat_map_resolution`) plus
  `show: bool`, and returns `(dependencies, trainer, recorder_before,
  recorder_after, progress_axes_before, progress_axes_after, memory_ax)`
  -- exercising the full before-executor / train / heat-map /
  after-executor structure at drastically reduced scale (Java's own
  `.forRunning()` preset, `max_episodes=500`, is far too slow for a smoke
  test per analysis section 10). `RunnerPongViewer.java` is intentionally
  NOT ported (animation out of scope, analysis section 2).

## Core coverage

* `tests/core/gadget/timer/test_cpu_timer.py` -- see "Additional tests
  added" above.
* `core.foundation.gadget.math.Accumulator` was deliberately NOT given a
  standalone core test file, matching the analysis section 4/10
  recommendation to fold it into a chapter-local `MeasuresCombLP`
  dataclass rather than porting a separate wrapper class (Java needs
  `Accumulator` only because primitives aren't mutable by reference;
  Python doesn't). `test_recorder.py` exercises `MeasuresCombLP`'s public
  contract (`add_reward`, `size()`) directly, which holds regardless of
  this internal implementation choice.

## Unresolved ambiguities (for chapter-converter / python-reviewer)

These are the same 2 quirks analysis section 10 flags as "the single
biggest judgment calls in this chapter's translation." Per this agent's
instructions, no test in this suite is written to force one resolution
over the other -- the ported Java tests already don't distinguish them,
and this suite deliberately preserves that:

1. **`ActionSelectorPong`'s always-index-0 "random" first action.** The
   Java `RandUtil.getRandomIntNumber(0, N_ACTIONS-1)` call always
   evaluates to `0`, so every generated rollout sequence deterministically
   starts with `selected_items[0]`, not a genuine 50/50 pick -- likely an
   unintended bug. `test_action_selector_pong.py` ports Java's exact
   assertions (sequence length, no-both-directions, distinct-action
   counts) without asserting WHICH candidate is chosen first, so it will
   pass whether the port reproduces the deterministic quirk or genuinely
   randomizes. Whichever choice is made should be documented in the
   production code with a comment, per analysis section 10's
   recommendation.
2. **`ActionSequenceRoller`'s `n_steps` off-by-one.** `n_steps` is
   computed after the conditional long-memory bootstrap value is
   appended to the rewards list, so it over-counts by 1 whenever a
   rollout ends non-terminal. `test_action_sequence_roller_pong.py`
   ports Java's exact `n_steps < n_actions` assertion, which holds
   identically under either interpretation (that test's rollout ends
   terminal, so no bootstrap append happens there either way) -- this
   suite does not add a new test that would force a choice.

Neither ambiguity blocks translation; both are inert with respect to the
tests in this suite by design. `python-reviewer` should confirm whichever
choice chapter-converter makes is deliberate and commented, not accidental.

One additional, lower-stakes judgment call worth a mention (not from
analysis section 10, found while writing plot tests): `RecorderPlotter`'s
Java implementation manually duplicates points via
`StairDataGenerator.generateWithEndStep` to visually extend the last step
one x-unit rightward, whereas Python's `ax.step(..., where="post")`
achieves an equivalent visual stair-step natively without that
duplication. `test_recorder_plotter.py`'s data-correspondence assertion
only checks a length-`>=`/prefix match rather than an exact array-length
match, so it passes under either approach -- flagged in that test's
docstring rather than picked for the implementation.
