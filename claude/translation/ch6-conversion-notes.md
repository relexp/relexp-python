# Chapter 6 Conversion Notes (chapter-converter)

## Chapter files translated

Domain (`src/chapters/ch6/domain/`) -- the generic, environment-agnostic
multi-step training framework:

* `agent/agent_grid_multi_step.py` -- `AgentGridMultiStepI` (Protocol).
* `trainer_dep/trainer_dependencies_multi_step.py` -- `TrainerDependenciesMultiStep`,
  `TrainerParametersMultiStepGrid`.
* `trainer_dep/return_calculator.py` -- `ReturnCalculator`.
* `trainer_dep/episode_info.py` -- `EpisodeInfo`.
* `trainer_dep/episode_generator.py` -- `EpisodeGeneratorGrid`.
* `trainer_dep/multi_step_result.py` -- `MultiStepResultGrid` (frozen dataclass).
* `trainer_dep/multi_step_results_generator.py` -- `MultiStepResultsGeneratorGrid`
  (returns a plain `list[MultiStepResultGrid]`; Java's `MultiStepResultsGrid`
  wrapper was dropped as it added nothing beyond `len()`/indexing).
* `trainers/after_episode.py` -- `TrainerStateActionControlAfterEpisode`.
* `trainers/during_episode.py` -- `TrainerStateActionControlDuringEpisode`,
  `ExperienceListCreator`, `MultiStepMemoryUpdater` (kept in one module;
  tightly coupled, all three exist only to serve this one trainer).
* `trainers/state_predictor.py` -- `TrainerStatePredictor` (no animation
  hook -- `AnimationGridMultiStepI`/`AnimationGridMsEmpty` were not
  translated; nothing in-scope calls `train(animation)` with a real
  animation, per `ch6-analysis.md` section 2/9).

Implem (`src/chapters/ch6/implem/`):

* `splitting/agent.py` -- `AgentGridMultiStepBestActionSplitting`,
  `AgentGridMultiStepRandomActionSplitting`,
  `AgentGridMultiStepLearnerPolicySplitting`.
* `splitting/start_state_supplier.py` -- `StartStateGridSupplierMostLeftSplitting`.
* `treasure/agent.py` -- `AgentGridMultiStepTreasure`.
* `factory/agent_factory.py` -- `create_splitting_best_action`,
  `create_splitting_random_action`, `learn_best_action_splitting`,
  `create_treasure`.
* `factory/trainer_dependencies_factory_splitting.py` -- `given_optimal_policy_splitting`,
  `given_random_policy_splitting`, `learn_policy_splitting_after_epis`,
  `learn_policy_splitting_during_epis`.
* `factory/trainer_dependencies_factory_treasure.py` -- `treasure`.

Plotting (`src/chapters/ch6/plotting/`):

* `grid_agent_plotter_multi_step.py` -- `GridAgentPlotterMultiStep` (thin
  adapter over the same rendering pattern as chapter 4's `GridAgentPlotter`,
  reading `agent.read(state)` instead of `read_value(state)`), plus a
  `plot_training_summary(dependencies, recorder, nof_digits)` helper
  shared by all four control-trainer runners (value heat map, policy heat
  map, RETURN/TD_ERROR/N_STEPS progress charts -- reuses chapter 4's
  `progress_measures_plotter.plot_progress_measure` unchanged).
* `error_band_plotter.py` -- `plot_error_band(ax, x_values, means, stds,
  label=None)`, a chapter-local mean+/-std-vs-hyperparameter band helper
  (`ax` is a required argument, not created internally, so callers can
  accumulate several bands on one shared axes across a sweep).
* `progress_measure_extractor_multi_step.py` -- `ProgressMeasureExtractorMultiStep`
  (after-episode trainer's per-episode `ProgressMeasures`; genuine
  `td_error`/`td_best_action`).
* `progress_measures_extractor_during.py` -- `ProgressMeasuresExtractorDuring`
  (during-episode trainer's; `td_best_action` hard-coded to `0.0`, matching
  Java's own quirk exactly).

These last two extractor modules live under `plotting/` (matching Java's
package) even though they're consumed by the trainers, not by runners --
they only exist to populate `ProgressMeasures` for later plotting.

## Runners translated (`run/ch6/`)

* `runner_trainer_state_action_control_after_episode_splitting.py`
* `runner_state_action_control_during_episode_splitting.py` (filename kept
  without "trainer_" to match the Java class name)
* `runner_trainer_state_action_control_after_episode_treasure.py`
* `runner_trainer_state_action_control_during_episode_treasure.py`
* `runner_trainer_state_predictor_splitting.py`
* `runner_plot_error_state10_versus_nsteps_and_learning_rate_splitting.py`
  (kept the Java filename verbatim for traceability even though the
  plotted quantity is "Average return", not a state-10 value -- documented
  in the module docstring, per `ch6-analysis.md` sections 3/10)

`RunnerPredictorSplittingAnimation` was not translated (Swing animation,
out of scope per `CLAUDE.md`).

Each of the four control-trainer runners' `main(n_episodes=..., backup_horizon=...,
learning_rate_start=0.1, show=True)` returns `(dependencies, trainer, axes)`
with `axes` a flat 5-element list built by `plot_training_summary`. The two
sweep runners return `(results, ax)` per the pinned test contract in
`tests/chapters/ch6/test_runner_smoke.py`.

## Important Python-specific decisions

* **No shared, stateful step `Counter` on `TrainerDependenciesMultiStep`.**
  Java stores one `Counter` on the dependencies record, reset at the top of
  `ExperienceListCreator.createExperiences` and consulted via
  `stepCounter().getCount()` to derive `tau`; `EpisodeGeneratorGrid`
  ignores that shared counter entirely and builds its own fresh, local one.
  Per `ch6-analysis.md` section 6/10's explicit permission, the Python port
  uses a single consistent pattern instead: both `EpisodeGeneratorGrid` and
  `ExperienceListCreator` build a fresh local `Counter.of_max_count(n_steps_max)`
  per call, and `ExperienceListCreator` derives `tau` directly as
  `len(experiences) - 1 - backup_horizon` (algebraically identical to
  Java's `stepCounter.getCount() - backupHorizon`, since Java's counter
  value at that point in the loop always equals `len(experiences) - 1`).
  `TrainerDependenciesMultiStep.get_step_counter()` (Java: dead code,
  returns a fresh `Counter` every call, never invoked anywhere in ch6) was
  dropped entirely.
* **`TrainerDependenciesMultiStep` recomputes its `LogarithmicDecay`
  schedules in `__post_init__`**, stored as `init=False` dataclass fields.
  This makes `dataclasses.replace(dependencies, trainer_parameters=...)`
  (used by `test_multi_step_memory_updater.py` to swap `gamma`, and by
  `test_trainer_state_predictor.py` to swap in a spy `agent`) correctly
  recompute (or safely no-op on) the derived decay objects, satisfying the
  test spec's requirement that these types support `dataclasses.replace`.
* **The gamma-power asymmetry between `ReturnCalculator` (explicit
  `gamma ** (step_future_exp - tau)` on the bootstrap term) and the
  agents' own `calculate_value_target` (no extra gamma power beyond
  `sum_rewards`'s own windowed discounting) was preserved exactly**, per
  `ch6-analysis.md` sections 6/10 and pinned by
  `test_multi_step_memory_updater.py`'s `gamma=0.5` exact-value cases. Not
  "fixed" to be consistent between the two paths.
* **`MultiStepMemoryUpdater` writes directly to `agent.get_memory().write(...)`**,
  bypassing `agent.fit(...)`/`calculate_value_target(...)` and the memory's
  own td-error clipping entirely -- real Java behavior, preserved as-is
  (pinned by the added `test_update_agent_memory_bypasses_the_agents_td_error_clipping`
  test).
* **`ProgressMeasureExtractorMultiStep` uses `zip(experiences, ms_results)`**
  (positional pairing) rather than literally translating Java's
  `msResults.resultAtStep(experiences.indexOf(experience))`. Java's
  `List.indexOf` returns the FIRST index matching by value equality, which
  is a latent bug whenever two experiences in the same episode happen to
  be equal (same state/action/reward/next-state/next-action) -- plausible
  in this deterministic grid environment. Since this extractor only feeds
  diagnostic `td_error`/`td_best_action` progress measures (never used for
  training) and no test pins its exact numeric values, position-based
  pairing (the evident intent) was used instead of reproducing the latent
  indexOf bug.
* **`AgentGridMultiStepI.read`** is one Python method
  `read(state_or_sa, action=None)`, dispatching on argument shape, per the
  test spec (mirrors `StateActionMemoryGrid.read`'s existing precedent).
* Splitting/treasure agent parameters: best/random-action and learner
  splitting agents use `default_value_state_action=0.0, discount_factor=1.0,
  td_max=10.0`; the treasure agent uses `td_max=100.0` -- matching
  `AgentGridMultiStepFactory`'s Java literals exactly.

## Test results

`python -m pytest tests/chapters/ch6 -v` -- **116 passed, 1 skipped, 1 failed**
(117 collected).

The skip is `test_fit_composes_bootstrapped_values_across_chained_fits` in
`test_agent_grid_multi_step_treasure.py`, an intentional
`pytest.mark.skip` mirroring Java's own `@Disabled` on that case (per the
test file's docstring) -- not a translation gap.

### The one failure: a pre-existing test-fixture artifact, not a translation bug

`test_trainer_state_predictor.py::test_horizon_3_predicts_closer_to_the_true_value_than_horizon_1`
fails intermittently at the level of floating-point noise
(`assert 5.218...e-15 < 3.441...e-15`, i.e. both values have already
converged to within double-precision epsilon of the true value 1.0).

Root cause, confirmed by direct reproduction: the test file's
`trainer_hor1`/`trainer_hor3` fixtures are `scope="module"` and
`TrainerStatePredictor.train()` is **not idempotent** (it does not reset
agent memory) -- since two different test functions in the module
(`test_horizon_1_predicts_state_values_close_to_the_true_goal_value` and
`test_horizon_3_predicts_closer_to_the_true_value_than_horizon_1`) both
call `trainer_hor1.train()` on the SAME shared fixture instance, `trainer_hor1`
ends up trained for 2000 cumulative episodes by the time the comparison
runs, vs. `trainer_hor3`'s single 1000-episode run -- pushing `trainer_hor1`'s
error down to the same floating-point noise floor as `trainer_hor3`'s,
where the "closer" comparison becomes an artifact of accumulated rounding
rather than a measurement of horizon-driven bias/variance.

The Java source (`TestTrainerStatePredictor.java`) does not have this
problem: JUnit's `@BeforeEach` reconstructs fresh `trainerHor1`/`trainerHor3`
instances before EVERY `@Test` method, so each Java test method trains
each trainer exactly once.

Verified the underlying algorithm is correct by training each trainer
exactly once in isolation (matching Java's per-test freshness):

```
horizon=1: value=0.999999999996268,  error=3.73e-12
horizon=3: value=0.9999999999999948, error=5.22e-15
```

horizon 3 converges roughly 700x closer to the true value than horizon 1
when each trainer is trained exactly once, confirming the chapter's
bias/variance point holds correctly in this Python port. The failure is a
property of the pre-written test's shared, non-reset module-scoped
fixtures (not something chapter-converter may modify per its role
definition), not of the production code. Flagged here for `python-fixer`/
`python-reviewer` rather than silently worked around.

## Unresolved problems

* The one test failure above is a test-file design issue (non-idempotent
  `train()` + module-scoped fixture reuse across multiple test functions
  that each call `.train()` again), not a production-code defect. No
  production code change can fix a comparison that only breaks because a
  shared fixture is over-trained relative to its counterpart; a genuine
  fix would need either function-scoped fixtures or `TrainerStatePredictor.train()`
  to reset agent memory on entry (a behavior change beyond a straight
  translation, since Java's `train()` doesn't reset memory either -- it
  relies on fresh trainers per test).
* Everything else chapter 6 needs from `src/core` was already present
  (per `ch6-conversion-notes.md`'s prior core-converter pass); no further
  core changes were needed here.
