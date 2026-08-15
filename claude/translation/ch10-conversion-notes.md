# Chapter 10 Core Conversion Notes -- core-converter

Scope: shared `src/core/` dependencies required by chapter 10, per
`ch10-analysis.md` sections 4/9 and `ch10-test-notes.md`. No chapter-10
domain code (`src/chapters/ch10/`, `run/ch10/`) was created here -- that
is `chapter-converter`'s job.

## Core files created

* `src/core/gadget/math/softmax.py` -- `softmax(values) -> list[float]`.
  Numerically-stable (max-subtracted) softmax, matching
  `core.foundation.gadget.math.SoftMax.softmax(double[])` exactly (max
  found first, `exp(x_i - max)` per element, normalized by the sum).
  Needed by `AgentBandit.actionProbabilities()`.
* `src/core/gadget/math/mean_and_std_memory_parameters.py` --
  `MeanAndStdMemoryParameters(z_mean, z_std)` frozen dataclass with an
  `.of()` factory, matching `core.foundation.gadget.math.MeanAndStdMemoryParameters`.
  Deliberately does **not** validate `z_std >= 0` (unlike `MeanAndStd`),
  since `z_std` is a log-std value and is legitimately negative. Needed by
  `MemoryCannon`.
* `src/core/nextlevelrl/gradient/__init__.py` -- new package (mirrors
  `core.nextlevelrl.gradient`; only `radial_basis` existed under
  `src/core/nextlevelrl/` before this).
* `src/core/nextlevelrl/gradient/gradient_mean_and_log_std.py` --
  `GradientMeanAndLogStd(mean, std)` frozen dataclass with `.of()` and
  `.clip(mean_max, log_std_max)` (delegates to the already-translated
  `src/core/util/math_util.clip`). The Java `MeanAndLogStd` inner payload
  record is folded directly into this dataclass rather than ported as a
  separate wrapper class (per `ch10-analysis.md` section 4's suggested
  collapse; `test_gradient_mean_and_log_std.py` assumes the flat form).
* `src/core/nextlevelrl/gradient/normal_distribution_gradient_calculator.py`
  -- `NormalDistributionGradientCalculator` with class constant
  `SMALLEST_DENOM = 1e-2`, a no-arg constructor defaulting to it, an
  `.of(smallest_denom)` factory, and `.gradient(action, mean, std) ->
  (grad_mean, grad_log_std)` returning a plain tuple (no `Pair`
  equivalent). Matches Java's `gradient(action, Pair<mean,std>)` formula:
  `denom = max(std**2, smallest_denom)`,
  `grad_mean = (action - mean) / denom`,
  `grad_log_std = (action - mean)**2 / denom - 1`.

## Core files extended

* `src/core/plotting_rl/error_band_moving_average.py` --
  `plot_error_band_moving_average` gained a `filter: bool = True` keyword.
  `filter=False` plots the raw `y_data` directly (no moving-average) with
  a zero-width band (`err_filtered = [0.0] * len(y_data)`); `n_windows` is
  accepted but has no effect in that path, matching Java's
  `ErrorBandPlotterBandit`/`Cannon`'s `ofNoFiltering(...)` (which passes
  an internally-fixed, unused `nWindows=1`). Default (`filter=True`)
  behavior is unchanged -- verified no regression for existing ch8/ch9
  callers (full `tests/core` suite still passes, see below).

## Existing core functionality reused (not re-translated)

* `src/core/gadget/math/mean_and_std.py` (`MeanAndStd`) -- used by
  `AgentCannon`/`MemoryCannon`/`AgentParametersCannon`.
* `src/core/gadget/math/logarithmic_decay.py` (`LogarithmicDecay`) --
  cannon's decaying learning rate.
* `src/core/util/math_util.py` (`clip`) -- reused directly inside
  `GradientMeanAndLogStd.clip()`; also needed later by `MemoryCannon.clip()`.
* `src/core/plotting_rl/error_band_moving_average.py` -- extended above,
  not duplicated.

## Python-specific decisions

* **Sampler unification (Java `NormDistributionSampler` vs.
  `NormalSampler`)**: per this agent's brief and `ch10-analysis.md`
  section 10, no new core sampler class was added. `NormDistributionSampler.sampleFromNormDistribution(mean, std)`
  is behaviorally identical to the already-translated
  `src/core/gadget/normal_distribution/normal_sampler.py`'s
  `NormalSampler.of(mean, std).generate_sample()` (both are
  `mean + std * gauss()`, unseeded). **Decision**: `chapter-converter`
  should have `AgentCannon.choose_action()` call
  `NormalSampler.of(mean, std).generate_sample()` directly (constructing
  a fresh `NormalSampler` per call is cheap and matches the Java class's
  own per-call `Random` reuse semantics closely enough) rather than
  porting a second, near-duplicate sampler class into core. Flagged here
  as the deliberate deviation `ch10-analysis.md` asked to have made
  explicitly.
* `NormalDistributionGradientCalculator` is a plain (non-frozen)
  `@dataclass` rather than frozen, since it holds no derived state beyond
  the single `smallest_denom` field and Java's version has a mutable-style
  `@AllArgsConstructor` with no immutability guarantee either; this is a
  minor idiomatic choice, not a behavioral one.
* `GradientMeanAndLogStd`/`MeanAndStdMemoryParameters` follow this
  codebase's existing `MeanAndStd` convention: frozen dataclasses with
  plain attributes and a static `.of()` factory, not Java-style zero-arg
  accessor methods.

## Not translated (confirmed unused by chapter 10)

* `core.nextlevelrl.gradient.SafeGradientClipper` and
  `FiniteDiffGradientCalculator` -- confirmed via grep that no chapter-10
  Java file references either; deferred to whichever chapter (11) actually
  uses them, per this agent's brief.
* `core.foundation.gadget.math.MeanAndLogStd` -- folded into
  `GradientMeanAndLogStd` rather than ported as a separate class (see
  above).

## Test status

```
MPLBACKEND=Agg python -m pytest \
  tests/core/gadget/math/test_softmax.py \
  tests/core/gadget/math/test_mean_and_std_memory_parameters.py \
  tests/core/nextlevelrl/gradient/test_gradient_mean_and_log_std.py \
  tests/core/nextlevelrl/gradient/test_normal_distribution_gradient_calculator.py \
  tests/core/plotting_rl/test_error_band_moving_average_unfiltered.py
```
-> **25 passed.**

Full regression check, `MPLBACKEND=Agg python -m pytest tests/core` ->
**234 passed** (confirms the `error_band_moving_average` extension did not
break any existing ch2-ch9 core test).

## Unresolved dependencies

None for core. All chapter-10 core gaps identified in `ch10-analysis.md`
section 4/9 are now filled. Chapter-level code
(`src/chapters/ch10/...`, `run/ch10/...`) is entirely unimplemented and is
`chapter-converter`'s responsibility next; `tests/chapters/ch10/*` will
continue to fail with `ModuleNotFoundError` until then.

---

# Chapter 10 Conversion Notes -- chapter-converter

Scope: `src/chapters/ch10/` (bandit + cannon domains, factories,
plotting) and `run/ch10/` (three non-animation runners), built against
the core dependencies and module paths `core-converter`/
`python-test-writer` already fixed above/in `ch10-test-notes.md`. No
Java files were modified. No existing test was modified.

## Chapter files created

Bandit domain (`src/chapters/ch10/bandit/domain/`):
* `agent/agent_parameters_bandit.py`, `agent/memory_bandit.py`,
  `agent/agent_bandit.py` -- softmax-policy agent; `choose_action` uses
  `random.random()` (unseeded, matching Java's `RandUtil`); `memory.add`
  is length-checked in-place accumulation.
* `environment/action_bandit.py` (`ActionBandit` enum with `.index` and
  `.from_index`), `environment/environment_parameters_bandit.py`,
  `environment/step_return_bandit.py`, `environment/environment_bandit.py`
  -- Bernoulli coin-toss `step`, unseeded.
* `trainer/experience_bandit.py`, `trainer/grad_log_calculator_discrete_actions.py`
  (`calc(index_action, prob_array)` -- plain one-hot-minus-prob-array list
  comprehension, no `ArrayUtil`/`ListCreatorUtil` equivalents needed),
  `trainer/trainer_parameters_bandit.py`, `trainer/recorder_bandit.py`,
  `trainer/episode_generator_bandit.py`, `trainer/trainer_dependencies_bandit.py`,
  `trainer/trainer_bandit.py`.

Cannon domain (`src/chapters/ch10/cannon/domain/`):
* `agent/agent_parameters_cannon.py`, `agent/memory_cannon.py`,
  `agent/agent_cannon.py` -- log-std-parameterized Gaussian policy;
  `choose_action` calls `NormalSampler.of(mean, std).generate_sample()`
  (the sampler-unification decision `core-converter` already flagged --
  implemented here exactly as specified, no second sampler class added).
  `update_memory` preserves the exact order: gradient clip -> memory
  add -> memory-value clip, every call.
* `environment/environment_parameters_cannon.py`,
  `environment/step_return_cannon.py`, `environment/environment_cannon.py`
  -- package named `environment` (spelling corrected from Java's
  `envrionment` typo, per `ch10-analysis.md`); deterministic ballistic
  formula, no Java accessor aliases (`kp()`/`v0()`/`g()`/`D()`) ported,
  per `ch10-test-notes.md` deviation #4.
* `trainer/experience_cannon.py`, `trainer/trainer_parameters_cannon.py`,
  `trainer/grad_log_calculator_continuous_action.py`,
  `trainer/recorder_cannon.py` (drops Java's debug `System.out.println`
  in `addRecording`, per `ch10-analysis.md`/test-notes), 
  `trainer/episode_generator_cannon.py`, `trainer/trainer_dependencies_cannon.py`,
  `trainer/trainer_cannon.py` -- the baseline/update-ordering pseudocode
  from `ch10-analysis.md` section 6/`ch10-test-notes.md`'s most heavily
  flagged risk is implemented literally: recorder is populated from
  pre-update `mean_and_std`/`grad_log`, then `update_agent_memory` runs,
  then `base` is updated using the same episode's `lr` and the
  pre-update `return_at_t - base` (a plain Python local, so recomputing
  it after the memory update still yields the pre-update value, matching
  Java's `base` field ordering exactly).

Factory (`src/chapters/ch10/factory/`): `factory_agent_parameters_bandit.py`,
`factory_environment_parameters_bandit.py`,
`factory_trainer_parameters_bandit.py` (renamed from Java's
`FactoryTrainerParameters`, per analysis/test-notes), and the cannon-side
equivalents. `factory_agent_parameters_cannon.py`'s `no_clipping`/
`clip_in_0_and_45_degrees` use `5e-324` for Java's `Double.MIN_VALUE`
(the smallest positive float64 subnormal, distinct from
`sys.float_info.min`) and `sys.float_info.max` for `Double.MAX_VALUE`,
exactly as `ch10-test-notes.md` specified.

Plotting (`src/chapters/ch10/plotting/`): `measures_bandit.py` (+
`measures_bandit_enum.py`), `measures_cannon.py` (+
`measures_cannon_enum.py`), `error_band_plotter_bandit.py`,
`error_band_plotter_cannon.py` -- both plotter modules are thin wrappers
around `core.plotting_rl.error_band_moving_average.plot_error_band_moving_average`
(`filter=True/False`, `n_windows`, `ax`), following the ch9
`plot_error_band_neural_one_dim_regression` precedent exactly. Both
raise `ValueError` on an empty recorder before touching the shared
plotter (matches Java's `Preconditions.checkArgument`).

**Deliberate deviation implemented (per explicit instruction and
`ch10-test-notes.md`)**: `MeasuresBanditEnum.GRADLOGRIGHT` reads
`grad_log_right` directly, NOT Java's `1 - gradLogRight` copy-paste bug.
`PROBRIGHT`'s `1 - prob_right` transform IS kept (meaningful, since the
two probabilities sum to 1).

## Runners created (`run/ch10/`)

* `runner_trainer_bandit.py` -- `main(n_episodes=100, learning_rate=0.9,
  n_windows_filtering=10, show=True) -> (trainer, [sum_rewards_ax,
  prob_left_ax, grad_log_left_ax])`. Defaults match Java's
  `IS_MANY_EPIS=false` path (`highLearningRateFewEpis()`); unlike Java's
  fixed switch between two hard-coded factories, `n_episodes`/
  `learning_rate` are exposed directly (per `ch10-test-notes.md`'s
  assumed signature) so smoke tests can use a small workload.
* `runner_trainer_cannon.py` -- `main(n_episodes=10_000, clip=True,
  n_windows_filtering=10, show=True) -> (trainer, [return_minus_base_ax,
  base_ax, angle_ax, distance_ax, mean_ax, std_ax])`. `n_episodes`
  overrides only the episode count of `forRunning()`'s trainer
  parameters, keeping its learning-rate-decay schedule
  (`1e-3 -> 1e-4`) and `denom_min_grad_log` (`1e-3`) intact, so a small
  smoke run still exercises the same decay shape (`LogarithmicDecay`'s
  `time_end` is set from the passed-in `n_episodes`, so `calc_out(i)`
  stays valid for `i < n_episodes` at any workload size).
* `runner_cannon_distance_plotter.py` -- `main(n_points=100, show=True)
  -> ax`. Sweeps angle from 0 to 90 degrees inclusive
  (`90.0 * i / (n_points - 1)`, matching ch9's linspace-style sweep
  precedent) through `EnvironmentCannon.step` directly, no
  agent/training. **Confirmed Java bug NOT reproduced**: Java's
  `RunnerCannonDistancePlotter` saves under
  `ConfigFactory.pathPicsConfig().ch11()` (chapter 11's folder); this
  Python runner has no save-path concept at all (returns `Axes`, per
  every other chapter's plotting convention), so the mix-up cannot
  recur -- flagged in the module docstring per `CLAUDE.md`.

`RunnerTrainerBanditAnimation`/`RunnerTrainerCannonAnimation` were not
translated (animations are not required per `CLAUDE.md` and
`ch10-analysis.md` section 2); their non-animated `train()` behavior is
already fully covered by `TrainerBandit`/`TrainerCannon`.

## One bug fixed during implementation (not present in Java, not in any
test's stated expectation, but load-bearing for chapter-10 tests)

`AgentParametersCannon._log(std)` originally called `math.log(std)`
directly. Java's `Math.log(0.0)` returns `-Infinity` rather than
raising; Python's `math.log(0.0)` raises `ValueError`.
`test_memory_cannon.py::test_clip_clamps_out_of_range_values` exercises
exactly this edge case (`mean_and_std_min = MeanAndStd.of(-1.0, 0.0)`).
Fixed by special-casing `std <= 0.0 -> -math.inf`, matching Java's IEEE
754 `Math.log` semantics instead of Python's exception-on-non-positive-input
behavior. This only affects the log-space clip-bound helpers
(`min_z_std`/`max_z_std`/`z_init`), not any other log call in the
chapter.

## Test status

```
MPLBACKEND=Agg python -m pytest tests/chapters/ch10/ -v   -> 116 passed
MPLBACKEND=Agg python -m pytest tests/core/ -q             -> 234 passed
```

Full-repo regression check, `MPLBACKEND=Agg python -m pytest tests/ -q`
-> 1230 passed, 1 skipped, 1 failed. The one failure
(`tests/chapters/ch8/test_correct_policy_when_trained.py::test_given_fee_2_when_trained_then_correct_actions[3-FeeEnum.NotCharging-A]`)
is a pre-existing stochastic/flaky ch8 test unrelated to this chapter
(no ch8 file was touched); re-running it in isolation
(`pytest tests/chapters/ch8/test_correct_policy_when_trained.py::test_given_fee_2_when_trained_then_correct_actions -q`)
passes all 8 cases.

## Unresolved issues

None for chapter 10. All files `ch10-test-notes.md` assumed module paths
for exist and match; every chapter-10 test and every extended/new core
test passes; the only observed failure is the unrelated pre-existing
ch8 flake noted above.
