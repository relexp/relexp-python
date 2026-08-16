# Chapter 11 Conversion Notes

## core-converter

### Verification performed

The java-analyzer's report (`ch11-analysis.md` section 4) claims all core
math chapter 11 needs is already present in `src/core` from chapters 6/9/10.
This was independently re-verified rather than trusted at face value:

* Cross-checked every `from src.core...` import across the newly written
  `tests/chapters/ch11/*.py` files against the actual current contents of
  `src/core` (file-by-file `Read`, not just existence checks).
* Ran `python -m pytest tests/chapters/ch11 --collect-only`: all 14
  collection errors are `ModuleNotFoundError: No module named
  'src.chapters.ch11'` (expected -- chapter-converter has not run yet).
  **None** of the collection errors reference a missing or mismatched
  `src.core` symbol.
* Ran `python -m pytest tests/core -q`: 234 passed, 0 failed -- existing
  core code is stable and unmodified.

### Result: no core files added or modified

Confirmed already present and correct, with exact API/semantics matching
what chapter 11 requires:

* `src/core/nextlevelrl/radial_basis/{rbf_network,kernel,kernels,
  activations,weights,weight_updater,td_error_clipper}.py` -- `Kernel.of_gammas`,
  `Kernels.add_kernel` / `get_activation_of_single_input`,
  `RbfNetwork.of` / `out_put` / `fit_from_errors` all match
  `RbfMemoryFactory`'s regular-grid construction and
  `ActorMemoryLunar`/`CriticMemoryLunar`'s read/fit paths.
* `src/core/nextlevelrl/gradient/{normal_distribution_gradient_calculator,
  gradient_mean_and_log_std}.py` -- `NormalDistributionGradientCalculator
  .gradient(action, mean, std)` returns `(grad_mean, grad_log_std)` in one
  call, denominator `max(std**2, smallest_denom)`, algebraically identical
  to Java's separate `gradientMean`/`gradientLogStd` calls. No
  chapter-local `MeanAndLogStd` type is needed (confirmed: nothing in the
  ch11 tests reads a raw `logStd` value outside this one gradient call).
  `GradientMeanAndLogStd.clip(mean_max, log_std_max)` clips both
  components symmetrically, matching `TestAgentActorMemory`'s clip case.
* `src/core/gadget/training/{train_data_err,value_calculator,train_data,
  weights}.py` -- `calculate_many_steps_value`, `calculate_advantage`,
  `calculate_temporal_difference_error` are exact free-function matches for
  `ValueCalculatorLunar`'s three formulas. `TrainDataErr` matches the
  `(dataCritic, dataMean, dataStd)` shape `TrainingDataCreator` needs.
* `src/core/gadget/normal_distribution/normal_sampler.py` --
  `NormalSampler.of(mean, std_dev).generate_sample()`; `std_dev=0`
  returns exactly `mean` (`random.gauss(mean, 0) == mean`), matching
  `chooseActionNoExploration`.
* `src/core/gadget/math/mean_and_std.py` -- `MeanAndStd.of` matches
  `actorMeanAndStd`'s return shape (with a strictly-safer `std >= 0`
  validation not present in Java, not a behavior change).
* `src/core/util/math_util.py` -- `clip` and `discounted_sum` (0-indexed
  `sum(v[i] * gamma**i)`) are exact matches for the n-step return formula
  used by `MultiStepResultsGenerator`.
* `src/core/gadget/cond/counter.py` -- `Counter.of_max_count(n_steps_max)`
  / `is_exceeded()` matches `EpisodeCreator`'s step-count loop guard.
* `src/core/plotting_rl/progress_plotting/{progress_measures,
  progress_measure_enum,recorder_progress_measures}.py` -- `ProgressMeasures`
  already carries every field ch11 needs (`sum_rewards, n_steps, td_error,
  td_error_clipped, grad_mean, grad_mean_clipped, std_actor,
  td_best_action`); `ProgressMeasureEnum` already has `RETURN, STD_ACTOR,
  TD_BEST_ACTION, GRADIENT_ACTOR_MEAN` (and the others). No additions
  needed.
* `src/core/plotting_rl/error_band_moving_average.py` -- the established
  matplotlib substitute for `PlotterProgressMeasures`; usable as-is for
  `LunarTrainerPlotter`'s 4 progress-measure charts.

### Unresolved dependencies for chapter-converter

None at the core level. Everything chapter 11 needs already exists in
`src/core` and is verified working (234/234 core tests pass). The
chapter-converter can proceed directly to building
`src/chapters/ch11/...`, `run/ch11/...` against these existing core
modules with no core gaps to fill first.

Two non-core items flagged by the analysis for the chapter-converter to
decide on while writing chapter-local code (not core-converter's concern,
noted here only for visibility):

* `ChangingHorizonPlotter`'s error-bar convention (raw `max-min` vs.
  half-range for matplotlib `errorbar`) -- the test suite already commits
  to half-range (`(max-min)/2`), documented in
  `tests/chapters/ch11/test_changing_horizon_plotter.py`.
* `PlotterHeatMapsAgent`'s "Force" heat map title/unit-label
  inconsistency in Java (title says "(N)" but plotted data is in kN) --
  tests do not assert a unit suffix either way, left as a chapter-level
  judgment call.

## chapter-converter

### Result: `pytest tests/chapters/ch11 tests/core -q` -> 359 passed, 0 failed

All 16 test files under `tests/chapters/ch11/` pass unmodified, alongside
the 234 pre-existing `tests/core` tests (no core changes were needed or
made).

### Chapter files translated (`src/chapters/ch11/`)

* `domain/environment/`: `lunar_parameters.py` (`LunarParameters`,
  frozen dataclass with `y_space`/`spd_space`/`clipped_force`, a local
  `_linspace` helper matching the ch9 factory's pattern since no core
  linspace utility exists), `state_lunar.py` (`StateLunar`, frozen
  dataclass -- Java's mutable `.copy()` is unnecessary since the
  dataclass is immutable), `step_return_lunar.py` (`StepReturnLunar`),
  `environment_lunar.py` (`EnvironmentLunar` + module-level
  `force_in_newton`/`force_in_kilo_newton`, replacing Java's
  `UnitConverterUtil`/JSR-363 units call with a plain `/1000`
  conversion), `radial_basis_adapter.py` (`as_input`/`as_y_pos`/
  `as_spd`), `start_state_suppliers.py` (`StartStateSupplierRandomAndClipped`,
  `StartStateSupplierRandomHeightZeroSpeed`, both frozen dataclasses --
  draw-then-clip preserved literally).
* `domain/agent/`: `agent_parameters_lunar.py` (`AgentParameters`),
  `actor_memory_lunar.py` (`ActorMemoryLunar` -- no `actor_mean_and_log_std`/
  `MeanAndLogStd`, per the analysis/test-writer's documented
  simplification), `critic_memory_lunar.py` (`CriticMemoryLunar`),
  `agent_lunar.py` (`AgentLunar` -- `gradient_mean_and_log_std` is a
  single call into the existing
  `NormalDistributionGradientCalculator.gradient(action, mean, std)`,
  wrapped into a `GradientMeanAndLogStd`; `NormalSampler.of(mean,
  std).generate_sample()` backs both `choose_action` and
  `choose_action_no_exploration` (std forced to 0), matching Java's
  single sampler code path).
* `domain/trainer/`: `trainer_parameters_lunar.py` (`TrainerParameters`),
  `experience_lunar.py`, `episode_info.py`, `trainer_dependencies_lunar.py`
  (`TrainerDependencies` -- 4 fields only, per the test-writer's note; no
  Java-style `CpuTimer`/`logTimer` was ported since nothing in the port
  needs wall-clock timing), `episode_creator.py`, `value_calculator_lunar.py`
  (thin wrapper over `core.gadget.training.value_calculator`'s free
  functions, kept as its own module for 1:1 comparability with Java's
  `ValueCalculatorLunar`), `multi_step_result.py` (`MultiStepResult`,
  frozen dataclass), `multi_step_results_generator.py`
  (`MultiStepResultsGenerator` -- the off-by-one bootstrap-state rule
  (`state_new_at_time(idx_end - 1)`) and the reward-window clipping to
  the episode length are preserved literally; verified against every
  `test_multi_step_results_generator.py` CSV-derived case),
  `training_data_creator.py` (`TrainingDataCreator`/`DataContainer` --
  the critic's fit error is the clipped advantage from the precomputed
  `MultiStepResult`, never a fresh `value_target - read_critic(state)`;
  this is the exact behavior `test_training_data_creator.py`'s
  "intervening critic fit" test pins), `trainer_lunar_multi_step.py`
  (`TrainerLunarMultiStep` -- generates all of an episode's n-step
  results up front from the pre-update agent, then fits critic+actor
  once per step in order; no `animation` parameter, matching the
  analysis's "no-op" guidance since animation is out of scope).
* `factory/`: `lunar_env_params_factory.py` (`produce_default`),
  `lunar_agent_params_factory.py` (`new_default`, sigma-to-gamma
  derivation), `trainer_params_factory.py` (`new_default`/`of`),
  `rbf_memory_factory.py` (`create_memory_many_centers`, position-then-
  speed kernel grid order preserved), `dependency_factory.py`
  (`produce`, `MAX_START_SPD = -2.0`), `progress_measures_factory.py`
  (`ProgressMeasuresFactory` -- `grad_mean`/`grad_mean_clipped` populated
  with the identical clipped-gradient-times-advantage value, matching
  Java's apparent duplication rather than "fixing" it into two distinct
  quantities; `results=None` forces both gradient measures to 0).

### Plotting translated (`src/chapters/ch11/plotting/`)

* `heat_maps_agent_plotter.py` -- `compute_grid_data` (pure, returns
  `(y_list, spd_list, data)` with `data[y_index][spd_index]`) and
  `plot_heat_maps` (3 `pcolormesh` heat maps: Force/Acceleration/Value,
  x="Speed (m/s)", y="Position (m)", replacing Java's XChart
  `HeatMapChart`). The Java "Force (N)"-vs-actually-kN title
  inconsistency was resolved by using the unit-free title `"Force"`
  (matches what the test suite asserts; avoids perpetuating or silently
  re-labeling a pre-existing Java-side units bug).
* `lunar_trainer_plotter.py` -- `plot_progress_measures` (4 filtered
  line charts via the existing `plot_error_band_moving_average`, episode
  index on x) and `plot` (combines progress + heat maps for the runner).
* `agent_evaluator.py` -- `AgentEvaluator.fraction_fails` and
  `plot_simulation` (3 named lines -- Acceleration/Speed/Position -- over
  a shared "Time (s)" x-axis and legend, replacing Java's file-saving
  `plotAndSavePicFromSimulation` with a returned `Axes`).
* `changing_horizon_plotter.py` -- `plot_n_step_results`, x="N - Step
  horizon", y="Average return", scatter-only (`fmt="s"`, no connecting
  line), no legend. Error bars use `(max-min)/2` (half-range) rather
  than Java's literal `max-min` magnitude, per the test-writer's already-
  documented design choice -- flagged again here for visibility, not
  reopened.

### Runners translated (`run/ch11/`)

`runner_trainer_lunar_multi_step.py`, `runner_step_horizon_evaluator.py`,
`runner_acceleration_vs_action_plotter.py`, `runner_kernels_plotter.py`
-- each takes small-workload keyword overrides plus `show: bool`,
per the ch8/ch9/ch10 convention the test suite assumed.
`RunnerTrainerLunarAnimation.java` was not translated (animation out of
scope, consistent with `domain/trainer/deprecated` and `animation` being
skipped entirely).

### Unresolved problems

None. All 359 tests in `tests/chapters/ch11` + `tests/core` pass with no
implementation compromises, tolerance loosening, or skipped tests.
