# Chapter 7 Test Notes (python-test-writer)

Tests only. No production Python code (`src/`, `run/`) was created or
modified. All 11 new test files under `tests/chapters/ch7/` were verified
to compile (`py_compile`) and to fail collection ONLY with
`ModuleNotFoundError: No module named 'src.chapters.ch7'` -- i.e. every
test is import-ready and waiting on `core-converter`/`chapter-converter`.

## Files created

```
tests/chapters/ch7/__init__.py
tests/chapters/ch7/test_fail_state_action_memory.py
tests/chapters/ch7/test_safety_layer.py
tests/chapters/ch7/test_fail_learner.py
tests/chapters/ch7/test_experience_grid_corrected_action.py
tests/chapters/ch7/test_agent_memory_penalizer_corrected_action.py
tests/chapters/ch7/test_progress_measure_extractor_safe.py
tests/chapters/ch7/test_trainer_dependency_safe_factory.py
tests/chapters/ch7/test_trainer_one_step_td_q_learning_with_safety.py
tests/chapters/ch7/test_plotting.py
tests/chapters/ch7/test_runner_smoke.py
```

## Java tests translated

* `TestFailStateActionMemory.java` -> `test_fail_state_action_memory.py`
  (all 6 cases) + 2 additional cases (untouched state returns all valid
  actions; a fail at one state doesn't leak into another state's
  non-fail-action set).
* `TestSafetyLayer.java` -> `test_safety_layer.py` (memory size == 9; all
  four parametrized correction tables, combined into one
  `pytest.mark.parametrize`; the 100-draw `{E, W}` randomness test at
  (1,1)+N, same draw count). The "no correction at an unrelated state"
  case was translated as a parametrization over all four `ActionGrid`
  members rather than one `ActionGrid.random()` draw -- a strictly
  stronger, deterministic version of the same claim. Added one extra
  invariant test (`correct` never substitutes one known-fail action for
  another).
* `TestFailLearner.java` -> `test_fail_learner.py` (all 3 cases) + 2
  additional cases: active learner adds nothing when no experience
  failed, and -- the most important addition -- a case where the agent's
  proposed action and the corrected/applied action DIFFER, confirming
  the layer keys on the corrected action, not the proposal (Java's own
  fixture happened not to exercise this distinction, since its one fail
  experience had `action_corrected == action_agent` by coincidence).
* `TestExperienceGridCorrectedAction.java` -> `test_experience_grid_corrected_action.py`
  (all cases) + `.state()`/`.step_return()` passthrough checks and a
  direct `.of(...)` wrap-and-read-back check.
* `TestAgentMemoryPenalizerCorrectedAction.java` -> `test_agent_memory_penalizer_corrected_action.py`
  (the one Java case) + 4 additional cases: the corrected action's own
  Q-value is left untouched; an uncorrected experience is never
  penalized; penalizing twice accumulates additively (`value_old +
  penalty` each call, not a fresh overwrite) -- this directly pins "not a
  learning-rate-scaled update"; and multiple experiences are penalized
  independently.
* `TestArgumentsDecoderSafe.java` -- not ported (pure JUnit CSV plumbing,
  superseded by `pytest.mark.parametrize`), per the analysis note.
* `TestTrainerOneStepTdQLearningWithSafetyHardCodedFails.java` -> ported
  verbatim as Section 2 of `test_trainer_one_step_td_q_learning_with_safety.py`
  (module-scoped fixture, `N_EPISODES = 10_000`, NOT shrunk, per spec).
  All three assertions preserved: min N_STEPS > 4 (start (0,1)), min
  N_STEPS > 3 (start (5,1)), average RETURN > 50.0. `dependencies.withStartStateSupplier(...)`
  was translated as `dataclasses.replace(dependencies1, start_state_supplier=...)`,
  since `TrainerGridDependencies` is a plain (non-frozen) dataclass with
  no existing wither method and I did not want to require
  core-converter to add one just for this test.

## Additional tests added (beyond direct Java ports)

* `test_progress_measure_extractor_safe.py` -- entirely new (no Java test
  exists for this class in isolation). Pins `sum_rewards`/`n_steps`
  arithmetic and, importantly, that `n_memory` is a live read of
  `safety_layer.memory_size()` at call time, not cached -- the
  prerequisite for the trainer-level "n_memory captured after
  fail_learner runs" ordering requirement.
* `test_trainer_dependency_safe_factory.py` -- entirely new (no Java test
  exists). Pins every chapter-7-specific parameter choice flagged in
  ch7-analysis.md section 6: `penalty_action_correction = -1` (note the
  SIGN, distinct from core's `+1.0` default), `n_steps_max = 100`, both
  decay schedules going to 10% of their start value, agent
  `default_value_state_action=0` / `discount_factor=1.0` / unclipped
  `td_max`, and `treasure_for_test() == treasure(10, 0.9, 0.1)`.
* `test_trainer_one_step_td_q_learning_with_safety.py` Section 1 -- six
  new unit tests against a tiny deterministic synthetic 1-step "corridor"
  scenario (mirroring `test_trainer_one_step_td_q_learning.py`'s
  fake-double style), specifically engineered so `safety_layer.correct`'s
  `random.choice` over a single-element non-fail-action list is
  deterministic without seeding. These directly pin:
  1. the environment is stepped with the CORRECTED action, never the
     proposed one;
  2. **the chapter's central subtlety** -- after one corrected step,
     `Q(s, action_corrected)` holds the TD-fit result and
     `Q(s, action_agent)` holds a completely separate, unconditional
     penalty value, via two different mechanisms;
  3. an uncorrected step gets only the TD fit, no penalty write;
  4. the passive learner never grows the layer, even on a failing
     corrected step;
  5. **the two-episode active-learner test** -- the single densest test
     in the suite: episode 1 (empty layer, uncorrected, fails) grows the
     layer, and the recorded `SIZE_MEMORY` for episode 1 is `1`, not `0`
     (proving the post-episode ordering: memory size is captured AFTER
     that same episode's fail-learner update); episode 2 (now corrected)
     shows the penalizer overwriting `Q(s, action_agent)` ADDITIVELY on
     top of the value episode 1's TD fit already put there
     (`-1.0 + -5.0 == -6.0`), not as a fresh overwrite;
  6. `train()` clears the recorder on a second call (`recorder.clear()`
     is the first line of Java's `train()`).

## Runner coverage

Three runner smoke-test groups in `test_runner_smoke.py`, all using
drastically reduced `n_episodes`/`n_samples` per CLAUDE.md ("Runner smoke
tests should use small workloads where practical") and
ch7-analysis.md section 10's explicit warning that the sweep runner is
18,000 full training runs at book scale:

* `run.ch7.runner_hard_coded_fail.main(n_episodes, learning_rate_start,
  prob_rand_start, show)` -> `(dependencies, trainer, axes)`. Verifies a
  small workload trains and plots, and that the safety layer stays fixed
  at 9 entries regardless of training.
* `run.ch7.runner_learned_fail.main(n_episodes, learning_rate_start,
  prob_rand_start, n_episodes_fewer, show)` -> `(dependencies, trainer,
  axes_full, fewer_recorder, axes_fewer)`. Verifies both plot sets are
  produced, and specifically that the "fewer iterations" recorder is
  built by COPYING the first `n_episodes_fewer` `SIZE_MEMORY` values with
  `sum_rewards=0.0`/`n_steps=0` placeholders (per ch7-analysis.md
  section 3), not by re-running training truncated.
* `run.ch7.runner_hard_coded_fail_avg_return_vs_learning_rate_and_prob_random.main(
  n_episodes, n_samples, learning_rates, prob_starts, show)` ->
  `(results, ax)`, mirroring ch6's
  `runner_plot_error_state10_versus_nsteps_and_learning_rate_splitting.py`
  sweep-runner contract exactly (nested dict results, one `plot_error_band`
  line per learning rate, legend labeled by learning-rate value,
  y-label "Average return").

## Plotting coverage

`test_plotting.py` covers two new chapter-7 plotting units plus their
combination:

* `plot_progress_measure_no_filtering` (`chapters.ch7.plotting.progress_measure_plotter_raw`).
* `show_and_save_plots` (`chapters.ch7.plotting.grid_plot_show_and_save_safe`)
  -- 5 axes: policy, values, RETURN (windowed), N_STEPS (windowed),
  SIZE_MEMORY (little-filtering).

**A significant discrepancy between ch7-analysis.md and the actual Java
source was found and corrected here** (documented at length in the test
file's own docstring, summarized below since it affects the interface
these tests specify):

ch7-analysis.md section 8 describes `PlotterProgressMeasures.plotAndSaveNoFiltering`
(the Java method behind the `SIZE_MEMORY` panel) as plotting "the raw
per-episode trajectory... explicitly *not* windowed/smoothed like
RETURN/N_STEPS are." Direct inspection of
`core/plotting_rl/progress_plotting/PlotterProgressMeasures.java` (lines
41-55) and `ErrorBandData.java` shows this is not accurate: **both**
`plotAndSave` and `plotAndSaveNoFiltering` route through the identical
`ErrorBandData.of(trajectory, nWindows)` moving-average machinery -- the
only difference is the window count (`N_WINDOWS = 10`, comment "for much
filtering", vs. `MANY_WINDOWS = 100`, comment "for little filtering").
Neither variant is literally unwindowed/raw; `plotAndSaveNoFiltering` is
a misnomer for "less filtering, not none."

Since ch4's existing `plot_progress_measure` (reused as-is for ch7's
RETURN/N_STEPS panels) already deliberately simplifies Java's XChart
moving-average math into a Matplotlib bucketed-window mean+/-std band
(an accepted, documented judgment call per ch4-analysis.md section 8),
I specified `plot_progress_measure_no_filtering` as the throughput
functionally faithful choice: **the same bucketed-window mechanism, just
with a much larger window count (`MANY_WINDOWS = 100`)**, not a literal
one-point-per-episode plot. This is verified directly in
`test_plot_progress_measure_no_filtering_is_finer_grained_than_plot_progress_measure`,
which asserts the no-filtering variant's plotted line has `min(MANY_WINDOWS,
len(data))` points vs. the windowed variant's `min(N_WINDOWS, len(data))`
points on the same data -- i.e. "little filtering" is tested as an
observable, checkable claim rather than asserted only in prose.

Both plot functions are still specified to raise `ValueError` on an
empty recorder, since that precondition IS present verbatim in both Java
methods (`Preconditions.checkArgument(!recorder.isEmpty(), ...)`).

If `chapter-converter` prefers a genuinely different design (e.g. a
`windowed: bool` parameter on the existing `plot_progress_measure`
instead of a separate function, or a literal per-episode scatter with no
windowing at all, diverging deliberately from Java), that is a legitimate
judgment call -- but should be flagged explicitly as a deviation from the
verified Java source, not treated as equivalent to it.

## Core coverage

No new `tests/core/` files. Every core dependency chapter 7 needs
(`TrainerGridDependencies`, `StateActionMemoryGrid`, `ExperienceGrid`,
`StepReturnGrid`, `ProgressMeasures.n_memory`, `ProgressMeasureEnum.SIZE_MEMORY`,
`RecorderProgressMeasures`'s `SIZE_MEMORY` extractor) already exists and
is already exercised by ch4/ch5/ch6 core tests, confirmed via direct
reading of each file (matches ch7-analysis.md section 4's "already
prepared for chapter 7" finding -- no gaps found).

## Interface assumptions made (for chapter-converter/core-converter)

These are commitments this test suite makes about the not-yet-written
production code, beyond what ch7-analysis.md section 9 already lists by
file path:

* **`FailLearnerI`/`Active`/`Passive` translated as two plain functions**,
  `fail_learner_passive(layer, experiences) -> None` and
  `fail_learner_active(layer, experiences) -> None`, importable from
  `chapters.ch7.domain.fail_learner.fail_learner` -- not a 3-class
  hierarchy. This is the judgment call ch7-analysis.md section 4 flagged
  as legitimately open; a `Protocol`-typed callable pair would also
  satisfy every test here as long as the two names/signatures hold.
* **`SafetyLayer.fail_memory`** is a plain public attribute (not
  `get_fail_memory()`), mirroring Java's `@Getter` but idiomatic Python
  per CLAUDE.md.
* **`TrainerOneStepTdQLearningWithSafety`** exposes `.dependencies`,
  `.recorder`, `.safety_layer`, `.fail_learner` as public attributes
  (mirroring Java's `@Getter`, and the existing
  `trainer.recorder.measures_list` precedent already used throughout the
  ch4 test suite), and `.train()` takes **no** animation parameter.
* **`TrainerDependencySafeFactory`/`SafetyLayerFactoryTreasure`
  translated as module-level functions** (`treasure(...)`,
  `treasure_for_test()`, `produce(dependencies)`), not classes with
  static methods -- matching the established convention in every
  existing ch4/ch6 factory module (`environment_parameters_treasure_factory.produce`,
  `treasure_runner_factory.produce_dependencies`, etc.), not Java's
  `@UtilityClass` static-method style.
* **`AgentGridParameters.td_max`** for the ch7 Treasure agent is
  `float("inf")`, translating Java's `Double.MAX_VALUE`, per
  ch7-analysis.md section 4's own explicit recommendation.
* **Runner `main(...)` return-value contracts** (documented at the top of
  `test_runner_smoke.py`) follow the ch4/ch6 precedent of returning
  `(dependencies, trainer, axes)`-shaped tuples with a `show: bool`
  keyword to suppress `plt.show()`, and episode/sample counts as
  overridable keyword arguments defaulting to the Java book-scale
  constants.

## Unresolved ambiguities

* The `plot_progress_measure_no_filtering` vs. Java's actual
  `plotAndSaveNoFiltering` naming/behavior mismatch (see "Plotting
  coverage" above) -- flagged for `python-reviewer` to double check
  against whatever `chapter-converter` actually implements, since "no
  filtering" as a function name is arguably still misleading for what is
  actually "windowed with 100 buckets instead of 10." I kept the name
  `plot_progress_measure_no_filtering` for traceability to Java's method
  name despite this, consistent with how `run/ch6/runner_plot_error_state10_...`
  keeps its literal (if slightly inaccurate) Java-derived name per
  ch6-analysis.md precedent.
* Per ch7-analysis.md section 10, whether `error_band_plotter.py` should
  be promoted from `chapters.ch6.plotting` to `core.plotting_rl` before
  ch7's sweep runner imports it is a `core-converter`/`chapter-converter`
  decision I did not need to resolve for testing purposes -- my sweep
  runner test only asserts observable behavior (`results` dict shape,
  `ax.lines`, legend labels), not which module `plot_error_band` is
  imported from, so the tests pass either way.
* `dataclasses.replace(dependencies1, start_state_supplier=...)` (used
  in the ported hard-coded-fails regression test in place of Java's
  `.withStartStateSupplier(...)`) shares `counters`/`experiences`/
  `lr_and_prob_rand_decay` object references between the two
  `TrainerGridDependencies` instances. This is harmless given
  `reset_before_episode()` resets/clears all mutable per-episode state at
  the start of every episode and the two trainers train strictly
  sequentially in the fixture -- but if `core-converter` ever makes
  training concurrent/interleaved, this sharing would need revisiting.
* The exact number of "little filtering" windows for a very short
  recorder (fewer than `MANY_WINDOWS` episodes) is asserted as
  `min(MANY_WINDOWS, len(data))`, mirroring `plot_progress_measure`'s
  existing `min(N_WINDOWS, len(y))` clamp -- not separately confirmed
  against Java's `ErrorBandData.of` (which raises
  `IllegalArgumentException` if `yData0.size() < nWindows` rather than
  clamping!). I did not port that stricter Java precondition, since ch4's
  already-established `plot_progress_measure` also does not enforce it
  (it clamps instead) and I did not want to introduce an inconsistency
  between the two sibling plot functions within the Python codebase.
