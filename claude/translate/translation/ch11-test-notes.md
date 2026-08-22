# Chapter 11 Test Notes (python-test-writer)

Tests only. No production Python code was created (`src/chapters/ch11`,
`src/core` for ch11 gaps, `run/ch11` do not exist yet -- these tests
define their target interface for the chapter-converter/core-converter
stages that run next).

All new files are under `tests/chapters/ch11/` (no new `tests/core/...`
files were needed -- every core dependency chapter 11 needs was already
translated and already has its own core-level tests, see below).

## Java tests translated

`C:/JavaCode/relexp-java/src/test/java/chapters/ch11/`:

* `TestEnvironment.java` -> `test_environment_lunar.py` (all 5 cases:
  not-terminal/not-fail step, terminal landing success, terminal landing
  failure, hovering force==mass*g gives zero net acceleration, force
  clipping above max has no additional effect).
* `TestAgent.java` -> `test_agent_lunar.py` (all 9 cases: zero-weight
  critic reads 0; gradient sign checks at action==mean/>mean/<mean;
  `chooseAction` stays within 3*std; actor fit direction for
  negative/positive advantage-weighted action; critic fit increases
  value at the fitted state; critic fit leaves a different state
  unaffected -- RBF locality).
* `TestAgentActorMemory.java` -> `test_agent_actor_memory.py`
  (zero-init-log-std -> std exactly 1 everywhere; nonzero-init -> std
  positive and generously bounded; fit toward a positive gradient
  increases both mean and std). **Deviation documented in the file's
  docstring**: Java's raw `actorMeanAndLogStd`/`MeanAndLogStd` reads are
  NOT translated -- per ch11-analysis.md sections 4/10, they have no
  remaining purpose once `AgentLunar.gradient_mean_and_log_std` is a
  single call to the existing
  `NormalDistributionGradientCalculator.gradient(action, mean, std)`.
  The Java assertions on raw `logStd` are ported through the
  `std = exp(logStd)` monotonic transform instead (exactly equivalent
  bounds), so no chapter-local `MeanAndLogStd` type or extra accessor is
  required.
* `TestAgentCriticMemory.java` -> `test_agent_critic_memory.py` (all 6
  cases: kernel-count-sized weight vector; zero-weight reads 0; fit one
  state converges; fit two states with different y/spd converge
  independently; RBF generalization -- many random-state fits toward one
  target still pull two probe states close to it).
* `TestEpisodeCreator.java` -> `test_episode_creator.py` (untrained
  zero-weight agent always ends in a failed transition), plus 2 small
  additions (episode never exceeds `n_steps_max`; each `create()` call
  redraws a fresh start state).
* `TestMultiStepResultsGenerator.java` -> `test_multi_step_results_generator.py`
  -- **ported with highest fidelity, per the task's explicit priority.**
  Every `@CsvSource` row across all 6 parameterized test methods (step
  horizons 1/3/5 at gamma 1.0 with a zero-weight critic; step horizon 3
  at gamma 1.0 with a critic fitted to 1.0; step horizon 3 at gamma 0.5;
  step horizon 3/gamma 0.5 with a critic fitted to 1.0 on the
  `[0,0,0,0,0,-100]` reward sequence) is reproduced literally as
  `pytest.mark.parametrize` rows with the exact same expected numbers
  and inline derivation comments copied from Java. The subtle
  `createGenerator` detail -- the AGENT's critic-memory RBF network is
  built with a SEPARATE `TrainerParameters` (learning_rate_critic=0.1,
  n_fits=20) from `dependencies.trainer_parameters` (which only
  overrides step_horizon/gamma/n_episodes, keeping default
  learning_rate_critic=1e-2/n_fits=1) -- is preserved exactly via a
  `_create_generator` helper, since getting this wrong would silently
  change how fast/whether the fitted-critic test cases converge.
* `TestMeanStd.java` -> **not duplicated**. Its `MeanAndStd.of`/
  `GradientMeanAndLogStd.clip` cases are already fully covered by
  `tests/core/gadget/math/test_mean_and_std.py` and
  `tests/core/nextlevelrl/gradient/test_gradient_mean_and_log_std.py`
  (both already exist from earlier chapters' core work) -- folding these
  in, per ch11-analysis.md section 9, rather than re-asserting identical
  behavior under a ch11-specific test name.

## Additional tests added

* **`test_training_data_creator.py`** -- direct unit test of
  `TrainingDataCreator.create` against hand-built `MultiStepResult`
  objects (no Java test exists for this class). *** This file directly
  encodes the intentional "critic fit error = clipped advantage, not a
  fresh `value_target - V(s)`" behavior the task called out ***: one
  test fits the critic substantially at the SAME state in between two
  identical `create()` calls for the same precomputed `MultiStepResult`,
  and asserts the resulting critic error is completely unaffected --
  proving `TrainingDataCreator` reuses the stale, precomputed
  `.advantage` field rather than re-reading the (now-different) critic.
  Also covers: clipping actually engages for an out-of-bounds advantage;
  actor mean/std errors are `clipped_gradient * clipped_advantage`.
* **`test_progress_measures_factory.py`** -- `sum_rewards`/`n_steps`
  pass-through; TD error/TD-error-clipped/TD-best-action numeric
  correctness for a deterministic (action==mean) single-step episode;
  the documented "`msrs=None` forces `grad_mean`/`grad_mean_clipped` to
  0" defensive branch, contrasted directly against the same episode with
  `msrs` provided (nonzero); the "`grad_mean_clipped` populated with the
  same value as `grad_mean`" behavior (not a bug to fix).
* **`test_trainer_lunar_multi_step.py`** -- small end-to-end smoke test
  (15 episodes, `n_steps_max=20`): recorder fills with one entry per
  episode; recorder is cleared (not accumulated) on a repeated `train()`
  call; critic weights move away from zero after training; no
  NaN/divergent returns. No Java test exercises `train()` end-to-end.
* **`test_start_state_suppliers.py`** -- pins the **draw-then-clip, not
  clip-then-draw** behavior flagged in ch11-analysis.md section 6: the
  degenerate training-style y-range `(yMax, yMax)` must return EXACTLY
  `y_max` on every single call (not merely "usually close"), since a
  clip-then-draw implementation would look identical for non-degenerate
  ranges but differ silently here.
* **`test_factories.py`** -- `LunarAgentParamsFactory`'s gamma-from-sigma
  derivation, `AgentParameters.clip_advantage`/`clip_td_error`,
  `TrainerParameters.gamma_pow_n` (including the `gamma=1.0` -> always
  1.0 edge case), `RbfMemoryFactory`'s full 6x6 kernel grid, and
  `DependencyFactory.produce`'s wiring (including the training
  start-state supplier's degenerate-height / falling-only-speed range).
* **`test_multi_step_results_generator.py`** also gets one extra
  RL-correctness test beyond the ported CSV tables: two widely-separated
  states are fitted to very different critic targets, and the generator
  is asserted to bootstrap the n=1 value target from the state stepped
  INTO (`stepReturn.state_new`), not the current (pre-action) state --
  the classic "used current instead of next state" bug class, checked
  via a closer-to-correct-than-to-wrong comparison rather than a brittle
  exact magnitude (robust to convergence-tolerance drift).

## Runner coverage

`tests/chapters/ch11/test_runner_smoke.py` covers all 4 non-animation
runners (`RunnerTrainerLunarAnimation`/animation is out of scope per
ch11-analysis.md section 2, matching the established chapter 4/6/10
pattern):

* `runner_trainer_lunar_multi_step` -- small workload
  (`step_horizon=2, n_episodes=5, n_evals=3`), checks the recorder fills,
  4 progress axes + 3 heat-map axes + a `[0,1]` fraction-fails value + 3
  simulation axes are all produced, and progress axes are x-labeled
  "Episode".
* `runner_step_horizon_evaluator` -- `n_episodes=5, n_evals_per_n=1,
  n_max=2`; checks the per-horizon results dict and the resulting axes'
  labels ("N - Step horizon" / "Average return").
* `runner_acceleration_vs_action_plotter` -- pure physics, no agent;
  checks the plotted line's data matches `EnvironmentLunar.acceleration`
  called directly (data-correspondence, not just import/labels).
* `runner_kernels_plotter` -- checks the scatter has exactly 36 points
  (the default 6x6 kernel grid) with the expected axis labels.

Every `main()` is assumed to accept small-workload keyword overrides
plus `show: bool`, per the ch8/ch9/ch10 precedent already established in
this repo -- if chapter-converter finds this impractical for any of
these runners, that should be raised rather than silently hard-coding
Java's `N_EPISODES = 10_000`/`5000` into the tested path.

## Plotting coverage

* `test_lunar_trainer_plotter.py` -- the 4 filtered progress-measure
  charts (RETURN/STD_ACTOR/TD_BEST_ACTION/GRADIENT_ACTOR_MEAN, x-labeled
  "Episode", y-labels matching each measure's description) plus the 3
  heat maps (Force/Acceleration/Value; x="Speed (m/s)", y="Position (m)").
  A pure `compute_grid_data` helper is tested directly for
  data-correspondence (grid values equal direct `agent.read_critic`/
  `environment.acceleration(agent.read_actor(...).mean)` reads) rather
  than reaching into Matplotlib heat-map internals.
* `test_agent_evaluator.py` -- `fraction_fails` is exactly 1.0 for an
  untrained zero-weight agent falling from a random height with zero
  speed (deterministic, mirrors `test_episode_creator.py`'s single-episode
  case across many episodes); the start-state-supplier-override
  constructor variant; `plot_simulation`'s 3 labeled lines (Acceleration/
  Speed/Position) over a "Time (s)" x-axis.
* `test_changing_horizon_plotter.py` -- x/y labels ("N - Step horizon" /
  "Average return"), no legend, scatter-only (no connecting line), and
  data correspondence for both the plotted mean-per-horizon and the
  error-bar half-heights. **Documented design decision (ch11-analysis.md
  section 10's flagged ambiguity)**: Java's XChart renders `max-min` as a
  literal symmetric error magnitude (total bar height `2*(max-min)`);
  this port instead uses `(max-min)/2` so Matplotlib's symmetric
  `errorbar` produces a total bar height of `max-min` -- a deliberate
  non-literal choice, flagged explicitly in the test file's docstring so
  chapter-converter/python-reviewer can revisit it if literal Java parity
  is preferred instead.

## Core coverage

No new `tests/core/...` files were needed. Every core dependency chapter
11 requires was already translated with existing tests from earlier
chapters' core-converter runs:
`core/nextlevelrl/radial_basis/*` (`RbfNetwork`/`Kernel`/`Kernels`),
`core/nextlevelrl/gradient/*` (`NormalDistributionGradientCalculator`,
`GradientMeanAndLogStd`), `core/gadget/training/*` (`TrainDataErr`,
`value_calculator.py`), `core/gadget/normal_distribution/normal_sampler.py`,
`core/gadget/math/mean_and_std.py`, `core/util/math_util.py`
(`clip`/`discounted_sum`), `core/gadget/cond/counter.py`,
`core/plotting_rl/progress_plotting/*`,
`core/plotting_rl/error_band_moving_average.py`. Verified each still
matches this chapter's exact call shape while writing these tests (e.g.
`RbfNetwork.fit_from_errors(data, n_fits)` batches the WHOLE supplied
data on every inner step, matching the manual per-epoch `TrainDataErr`
rebuild pattern ported from Java's `fitMemory` test helpers).

## Assumed target interface (production code does not exist yet)

Each test file's module docstring documents its own assumed module
path/API in detail. Summary of the naming decisions made (all
idiomatic-Python translations of the Java names, snake_case, following
this repo's existing `AgentParametersCannon`-style "keep the Java class
name, split into per-concept files" convention):

* `AgentParameters`, `TrainerParameters`, `LunarParameters`, `StateLunar`,
  `StepReturnLunar` etc. are assumed to be **frozen dataclasses**, so
  `dataclasses.replace(...)` stands in for Java's `@With` builder methods
  (`.withGamma(...)`, `.withInitWeightLogStd(...)`, etc.) -- no chapter
  needs to hand-write `with_*` methods.
* `MultiStepResultsGenerator.generate(...)` returns a **plain
  `list[MultiStepResult]`**, no `MultiStepResults` wrapper class (per
  ch11-analysis.md section 9's explicit simplification note).
* No `MeanAndLogStd` type and no `actor_mean_and_log_std` accessor (see
  above) -- `actor_mean_and_std` is the only actor read needed.
* `@UtilityClass`-style Java factories (`LunarEnvParamsFactory`,
  `LunarAgentParamsFactory`, `TrainerParamsFactory`, `RbfMemoryFactory`,
  `DependencyFactory`) become **plain modules with module-level
  functions** (`produce_default()`, `new_default(ep)`, `of(...)`,
  `create_memory_many_centers(...)`, `produce(...)`), matching this
  repo's chapter 10 factory convention -- not classes with static
  methods.
* `ChangingHorizonPlotter`'s Java `ResultsNStep` record becomes a plain
  `dict[int, list[float]]` (`{n_steps: [repeat averages]}`) rather than a
  ported wrapper class.
* `TrainerDependencies` is assumed to need only 4 fields for every test
  in this suite (`agent`, `environment`, `trainer_parameters`,
  `start_state_supplier`) -- Java's `CpuTimer timer` /
  `logTimer()`/`timeInSecondsAsString()` are never exercised by any test
  here; if chapter-converter adds a `timer` field for parity, it MUST
  have a default value so every `TrainerDependencies(agent=..., ...)`
  call in this suite keeps working unmodified.

## Unresolved ambiguities

* **Error-bar convention** for `ChangingHorizonPlotter` -- resolved as a
  documented design choice (half-range, see Plotting coverage above),
  not left open, but flagged for python-reviewer to confirm/override.
* **`PlotterHeatMapsAgent`'s "Force" chart title says "(N)" in Java**
  (`FORCE = "Force (N)"`) **while the plotted data is the actor's raw
  mean output, which is in kN** (the same unit the environment's `step`/
  `acceleration` expect as input, per `RadialBasisAdapter`/
  `LunarParameters.forceMin/forceMax` being kN-scaled) -- this looks like
  a pre-existing Java-side unit-label inconsistency, not something
  introduced by translation. This test suite does not assert a title
  string containing "(N)" or "(kN)" for the Force heat map (only tests
  the title `"Force"` without a unit suffix) specifically to avoid
  either perpetuating or silently "fixing" a units bug that belongs to
  the Java source; chapter-converter/python-reviewer should decide
  whether to carry the `(N)` label as-is or correct it, independent of
  these tests.
* **`AgentLunar`'s internal `sampler`/`grad_calc` fields** are not
  pinned by any test as literal dataclass fields -- only the public
  behavior (`choose_action`, `choose_action_no_exploration`,
  `gradient_mean_and_log_std`) is tested, since `NormalSampler`/
  `NormalDistributionGradientCalculator` are already stateless/unseeded
  in this codebase and chapter-converter has freedom over whether
  `AgentLunar` stores instances of them or constructs them per call.
