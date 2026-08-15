# Chapter 10 Test Notes -- python-test-writer

Scope: Python tests specifying chapter 10's behavior, written per
`ch10-analysis.md`. No production Python code was created or modified.
Java was not touched. Chapter 10's production code (`src/chapters/ch10/`,
`run/ch10/`, and several new `src/core/` dependencies) does **not** exist
yet -- every new test module fails at collection/import time with a
clean `ModuleNotFoundError` (verified below), exactly the expected state
per this agent's brief.

## Verification performed

```
python -m py_compile <all 27 new files>          # no syntax errors
pytest tests/chapters/ch10 tests/core/gadget/math/test_softmax.py \
       tests/core/gadget/math/test_mean_and_std_memory_parameters.py \
       tests/core/nextlevelrl \
       tests/core/plotting_rl/test_error_band_moving_average_unfiltered.py \
       --collect-only -q --continue-on-collection-errors
```
-> 15 tests collected cleanly (the 3 runner-smoke-importable groups,
whose `run.ch10.*` imports happen inside test bodies, plus the 4
unfiltered-error-band tests, which only depend on the ALREADY-EXISTING
`plot_error_band_moving_average`); 22 collection errors, every one a
plain `ModuleNotFoundError` for a not-yet-implemented `src.chapters.ch10.*`
/ `src.core.gadget.math.softmax` / `src.core.nextlevelrl.gradient.*`
module -- no other error type, confirming these are well-formed
specifications waiting on production code, not broken test files.

## Java tests translated

All 11 Java test files under
`C:\JavaCode\relexp-java\src\test\java\chapters\ch10`:

| Java test | Python test | Notes |
|---|---|---|
| `TestAgentBandit.java` | `tests/chapters/ch10/test_agent_bandit.py` | All 5 cases translated (probs sign check, statistical action-count checks x3, updateMemory push), plus 2 additions: probs-sum-to-one, exact 50/50 initial state, and a zero-return-is-a-no-op RL-correctness check. |
| `TestAgentCannon.java` | `tests/chapters/ch10/test_agent_cannon.py` | All 3 cases translated (init mean/std, sigma-rule action sanity, exact update arithmetic), plus 1 addition: gradient-clip-before-scaling RL-correctness check with a huge raw gradient and a tight `gradz*Max`. |
| `TestEnvironmentBandit.java` | `tests/chapters/ch10/test_environment_bandit.py` | All 4 statistical cases translated verbatim (100-draw, >80/<=80 thresholds), plus 1 addition: reward is always exactly 0 or `reward_coin`. |
| `TestEnvironmentCannon.java` | `tests/chapters/ch10/test_environment_cannon.py` | Both cases translated (45deg/22.5deg -- Java's comment "2 degrees" for `pi/8` was itself wrong, `pi/8` is 22.5deg; the Python test name/comment corrects this without changing the tested value), plus 3 additions: determinism given the same action, closed-form-formula cross-check, and a `angle=0 -> distance=0` boundary check. |
| `TestGradLogCalculator.java` | `tests/chapters/ch10/test_grad_log_calculator_discrete_actions.py` | All 3 worked-example cases translated verbatim (incl. worked example 10.3), plus 2 additions: grad-log sums to zero, taken-action component equals `1 - its probability`. |
| `TestGradLogCalculatorContinuousAction.java` | `tests/chapters/ch10/test_grad_log_calculator_continuous_action.py` | All 5 `@CsvSource` rows translated via `pytest.mark.parametrize` (incl. book worked example 10.9), plus 1 addition: `denomMinGradLog` is actually wired from `TrainerParametersCannon`, not silently defaulted. |
| `TestMemoryBandit.java` | `tests/chapters/ch10/test_memory_bandit.py` | All 4 cases translated verbatim, plus 1 addition: `add()` accumulates across repeated calls. |
| `TestMemoryCannon.java` | `tests/chapters/ch10/test_memory_cannon.py` | All 4 cases translated verbatim, plus 2 additions: `clip()` bounds zStd in LOG space against precomputed log bounds (not by clipping exponentiated std and re-logging), and `add()` accumulates. |
| `TestRecorderBandit.java` | `tests/chapters/ch10/test_recorder_bandit.py` | Both cases translated (Java's `withSumRewards` wither -> `dataclasses.replace`), plus `clear()` coverage and 3 additions covering `MeasuresBanditEnum`'s three "transformed" entries (PROBRIGHT, GRADLOGRIGHT, GRADLOGLEFT) -- see "Deliberate deviation" below for GRADLOGRIGHT. |
| `TestTrainerBandit.java` | `tests/chapters/ch10/test_trainer_bandit.py` | The 100-episode end-to-end case translated verbatim (same lr=0.1, HIGH_PROB=0.7/LOW_PROB=0.3 thresholds), plus 3 additions: recorder-size invariant, `train()` clears prior recordings on retrain, and a fully deterministic pre-update-ordering regression test (see "Additional tests" below). |
| `TestTrainerCannon.java` | `tests/chapters/ch10/test_trainer_cannon.py` | The 10,000-episode end-to-end convergence case translated verbatim (same `forRunning()` fixture, `TOL_ANGLE_RAD=1e-1`, ~32deg target), plus 2 additions: a 25-episode smoke-scale variant of the size invariant (CLAUDE.md "small workloads where practical"), and a fully deterministic baseline/update-ordering regression test reproducing the exact documented algorithm step-by-step (see "Additional tests" below -- this is the single most important new test in the chapter, per `ch10-analysis.md` section 10's top-flagged risk). |

## Additional tests added (beyond literal Java translation)

* **`tests/chapters/ch10/test_measures_bandit.py`** (new, no Java test
  exists): `MeasuresBandit.get_measures`'s single-experience assertion
  and field mapping, plus `MeasuresBanditEnum.SUMREWARDS`/`PROBLEFT`
  reading their fields correctly.
* **`tests/chapters/ch10/test_measures_cannon.py`** (new, no Java test
  exists): `MeasuresCannon.get_measures`'s field mapping, plus every
  `MeasuresCannonEnum` entry -- especially that ANGLE/MEAN/STD convert
  radians to degrees for plotting while DISTANCE/GRADLOGZMEAN/GRADLOGZSTD
  do not.
* **`tests/chapters/ch10/test_recorder_cannon.py`** (new, no Java test
  exists): mirrors `test_recorder_bandit.py`'s coverage (empty/add/
  trajectory/size/clear/insertion-order) for the previously-untested
  `RecorderCannon`.
* **`tests/chapters/ch10/test_factory_bandit.py`** /
  **`test_factory_cannon.py`** (new, no Java tests exist for any factory
  class -- `ch10-analysis.md` section 7 explicitly flags this gap):
  every factory function's exact hand-typed constants
  (`z=[3,1]`/`[1,1]`/`[1,3]`, `HIGH_PROB=0.9`/`MODERATE_PROB=0.6`,
  `ANGLE_MAX_RAD`/`INIT_ANGLE_MEAN`/`INIT_ANGLE_STD`/`GRADZ_*_MAX`,
  `createDefault()`'s ballistic constants, all three
  `FactoryTrainerParametersCannon` presets). A translation slip in any
  of these would silently distort a runner's plotted output without any
  other test catching it -- the same rationale `ch9-test-notes.md`
  applied to `TrainDataLinearFitterFactory`/`Radial3dFactory`.
* **`tests/chapters/ch10/test_error_band_plotter_bandit.py`** /
  **`test_error_band_plotter_cannon.py`** (new, no Java tests exist):
  empty-recorder guard, axis labeling, filtered-vs-raw data shape, and
  (cannon) that the MEAN/STD charts actually carry degree-scale values
  end-to-end through the plotting pipeline, not just at the measures
  level.
* **`tests/chapters/ch10/test_runner_smoke.py`** (new): covers the 3
  non-animation runners (`RunnerTrainerBandit`, `RunnerTrainerCannon`,
  `RunnerCannonDistancePlotter`). Animation runners are skipped per
  CLAUDE.md/`ch10-analysis.md` section 2.
* **`tests/core/gadget/math/test_softmax.py`** (new CORE dependency,
  no Java test exists): uniform/higher-probability/sums-to-one checks,
  a worked-example cross-check, a shift-invariance property test, and a
  large-input overflow-safety test that would fail under a naive
  (non-max-subtracted) implementation.
* **`tests/core/gadget/math/test_mean_and_std_memory_parameters.py`**
  (new CORE dependency, no Java test exists): pins that (unlike
  `MeanAndStd`) this type must NOT reject a negative `z_std` (it's a log).
* **`tests/core/nextlevelrl/gradient/test_gradient_mean_and_log_std.py`**
  (new CORE dependency, no Java test exists): `.of()`/`.clip()` behavior,
  including independent mean/std clip bounds and no-mutation.
* **`tests/core/nextlevelrl/gradient/test_normal_distribution_gradient_calculator.py`**
  (new CORE dependency, no Java test exists at this level -- only via
  the chapter-10 wrapper): the closed-form gradient formula directly,
  plus explicit default-vs-explicit `smallest_denom` floor-crossing
  behavior (`SMALLEST_DENOM = 1e-2` when unset).
* **`tests/core/plotting_rl/test_error_band_moving_average_unfiltered.py`**
  (new, extends an ALREADY-EXISTING core file): the new `filter: bool`
  keyword this chapter needs (`ErrorBandPlotterBandit`/`Cannon`'s
  `ofNoFiltering` variant), plus a regression check that the existing
  filtered default behavior is unchanged by the extension.

## Deliberate deviations from Java (flagged, not silently applied)

1. **`MeasuresBanditEnum.GRADLOGRIGHT`** -- Java maps `1 - gradLogRight`
   (`ch10-analysis.md` sections 2/10 flag this as a very likely
   copy-paste artifact from the adjacent `PROBRIGHT` entry: `1 -
   probRight` is a meaningful transform for probabilities that sum to 1,
   but a gradient value and its action-complement do NOT sum to 1, so
   `1 - gradLogRight` has no interpretation). **Decision made here**:
   `test_recorder_bandit.py::test_trajectory_grad_log_right_is_read_directly_not_transformed`
   specifies `GRADLOGRIGHT` reading `grad_log_right` directly, not
   `1 - grad_log_right`. `PROBRIGHT`'s `1 - prob_right` transform IS kept
   (it is meaningful) -- see
   `test_trajectory_prob_right_re_derives_prob_left_from_prob_right`.
   **If a reviewer instead wants literal Java parity for GRADLOGRIGHT,
   this single test must be updated together with the production enum.**
2. **Java's `Double.MIN_VALUE`** (`~4.9e-324`, smallest positive
   subnormal double, used as `noClipping`/`clipIn0And45Degrees`'s std
   lower bound) is assumed ported as the Python literal `5e-324`
   (Python float64 supports the same subnormal range) rather than
   `sys.float_info.min` (`~2.2e-308`, the smallest *normal* double --
   NOT the same value, and would change the std lower bound by ~200
   orders of magnitude). Pinned in
   `test_factory_cannon.py::test_no_clipping_min_std_is_a_tiny_positive_finite_value`
   (must be `> 0` and `log()`-finite) and
   `test_factory_cannon.py::test_no_clipping_bounds_are_effectively_unbounded`
   (upper bounds use `sys.float_info.max`, which DOES match Java's
   `Double.MAX_VALUE` exactly).
3. **`FactoryTrainerParameters` (bandit) renamed
   `factory_trainer_parameters_bandit.py`** for symmetry with the cannon
   side's `FactoryTrainerParametersCannon` (`ch10-analysis.md` section 9's
   own suggestion) -- purely a module-naming choice, no behavioral change.
4. **`EnvironmentParametersCannon`'s Java accessor aliases**
   (`kp()`/`v0()`/`g()`/`D()`) are NOT ported -- tests read the full
   field names (`wind_resistance_coefficient`, `speed_init`,
   `constant_of_gravity`, `distance_target`) directly, per CLAUDE.md
   ("avoid unnecessary getters/setters... that provide no value in
   Python").
5. **`GradientMeanAndLogStd`/`MeanAndStdMemoryParameters`** are specified
   as plain-attribute dataclasses (`.mean`/`.std`, `.z_mean`/`.z_std`),
   not Java-style zero-arg accessor methods (`.mean()`/`.std()`) --
   matches this codebase's own already-existing `MeanAndStd` convention.
   Derived/computed values that require actual work each call
   (`AgentCannon.mean_and_std()`, `MemoryCannon.mean()`/`.std()`,
   `AgentBandit.action_probabilities()`) ARE kept as method calls, since
   they are not simple stored fields.

## RL-correctness regression tests (the two most important additions)

* **`test_trainer_bandit.py::test_probs_and_grad_log_are_recorded_from_pre_update_memory`**
  -- monkeypatches `choose_action`/`environment.step` to force a
  deterministic always-LEFT/always-rewarded episode sequence (Java has
  no seeding at all, but this specific ordering property needs a
  controlled, non-zero reward to be reliably distinguishable from a
  no-op), then hand-drives the exact documented update rule and asserts
  the ENTIRE `PROBLEFT` trajectory matches element-wise. Would fail if
  `chapter-converter` accidentally computed probs/gradLog AFTER the
  memory update instead of before.
* **`test_trainer_cannon.py::test_baseline_and_memory_update_ordering_matches_the_documented_algorithm`**
  -- `ch10-analysis.md` section 10's single most heavily flagged risk
  ("Baseline update timing... easy to get subtly wrong... without
  changing any single-episode test's outcome but changing the entire
  training trajectory's convergence dynamics"). Exploits the fact that
  `EnvironmentCannon.step` is fully deterministic (only
  `AgentCannon.choose_action` is stochastic) to monkeypatch a fixed
  4-action sequence and hand-drive an independent reference
  implementation of the full algorithm (`base` update strictly AFTER the
  policy-memory update, using the pre-update `return - base` and the
  SAME per-episode `lr`), then asserts the real `TrainerCannon`'s
  recorded `RETURN_MINUS_BASE`/`BASE` trajectories and final
  `mean`/`log(std)` match to `abs=1e-9`.

## Runner coverage

`tests/chapters/ch10/test_runner_smoke.py` covers the 3 non-animation
Java runners under `C:\JavaCode\relexp-java\src\run\java\ch10`
(`RunnerTrainerBanditAnimation`/`RunnerTrainerCannonAnimation` skipped
per CLAUDE.md). Assumed `run/ch10/*.py` signatures, following ch8/ch9
precedent of small-workload keyword overrides plus `show: bool`:

* `run/ch10/runner_trainer_bandit.py`:
  `main(n_episodes=100, learning_rate=0.9, n_windows_filtering=10, show=True) -> (trainer, axes)`,
  `axes=[sum_rewards_ax(filtered), prob_left_ax(unfiltered), grad_log_left_ax(unfiltered)]`.
  Tested with `n_episodes=30` (workload) and `n_episodes=100,
  learning_rate=0.9` (learning-direction check, matching Java's default
  `IS_MANY_EPIS=false` -> `highLearningRateFewEpis()` path). Unlike
  Java's fixed `IS_MANY_EPIS` switch between two hard-coded factories,
  `n_episodes`/`learning_rate` are exposed directly for testability.
* `run/ch10/runner_trainer_cannon.py`:
  `main(n_episodes=10000, clip=True, n_windows_filtering=10, show=True) -> (trainer, axes)`,
  `axes` has 6 entries: RETURN_MINUS_BASE, BASE, ANGLE, DISTANCE, MEAN,
  STD (all filtered, per `ch10-analysis.md` section 8). Tested with
  `n_episodes=15`.
* `run/ch10/runner_cannon_distance_plotter.py`: `main(n_points=100,
  show=True) -> ax` (single line, angle-in-degrees vs. distance; no
  agent/training). Tested with `n_points=20`, including a direct
  data-correspondence check against `EnvironmentCannon.step` called
  independently. **Must NOT reproduce Java's confirmed `ch11()`
  output-path bug** (`ch10-analysis.md` sections 3/9/10) -- no test
  depends on any save path since Python plotting returns `Axes`.

If `chapter-converter` finds any of these workload sizes hard-coded and
impractical to override, that should be documented rather than silently
worked around (per this agent's "do not alter production code" mandate).

## Plotting coverage

* `tests/chapters/ch10/test_error_band_plotter_bandit.py` /
  `test_error_band_plotter_cannon.py` cover the chapter's `plotting`
  wrappers directly (empty-recorder guard, "Episode" x-label, measure
  description as y-label, filtered-vs-raw data shape, degree-scale MEAN/
  STD data).
* Both are assumed to delegate to the shared, chapter-agnostic
  `core.plotting_rl.error_band_moving_average.plot_error_band_moving_average`
  (already implemented, per ch9), extended here with the new `filter:
  bool = True` keyword -- see
  `tests/core/plotting_rl/test_error_band_moving_average_unfiltered.py`.
  This mirrors ch8's `plot_error_band_parking`/ch9's delegation pattern
  exactly (single shared filtering algorithm, chapter-local axis
  labeling/measure lookup only).
* `run/ch10/runner_cannon_distance_plotter.py`'s single line chart is a
  plain `ax.plot(...)` call, no reusable abstraction needed (matches
  `ch10-analysis.md` section 4's own assessment) -- covered via
  `test_runner_smoke.py`.
* All plot tests use `matplotlib.use("Agg")` and assert on meaningful
  properties (axis labels, line data, series count), never pixels.

## Core coverage

New CORE dependencies required by this chapter (`ch10-analysis.md`
section 4/9), all covered here even though none has any Java test:
`src/core/gadget/math/softmax.py`,
`src/core/gadget/math/mean_and_std_memory_parameters.py`,
`src/core/nextlevelrl/gradient/gradient_mean_and_log_std.py`,
`src/core/nextlevelrl/gradient/normal_distribution_gradient_calculator.py`,
and an extension to the already-implemented
`src/core/plotting_rl/error_band_moving_average.py`.

**Not ported** (per `ch10-analysis.md` section 4, confirmed unused by
chapter 10): `SafeGradientClipper`, `FiniteDiffGradientCalculator` --
deferred to whichever chapter (11) actually calls them.

**Sampler unification** (`ch10-analysis.md` section 10's flagged
ambiguity): whether `AgentCannon.choose_action()` reuses the existing
`core.gadget.normal_distribution.NormalSampler` (constructed/replaced
per call, or given a stateless `sample(mean, std)` sibling) or ports
`NormDistributionSampler` as a literal separate class is left as a
`chapter-converter` implementation choice -- no test here depends on
which concrete sampler class is used internally, only on
`AgentCannon.choose_action()`'s observable statistical behavior
(`test_agent_cannon.py::test_correct_action`, the sigma-rule bound) and
`EnvironmentCannon`'s full determinism (no dependency on the bandit
side's sampler at all).

## Assumed module paths (for chapter-converter)

Everything below is **not yet implemented**; module paths are this
agent's best-guess specification (following `ch10-analysis.md` section 9
with idiomatic Python naming/structure), to be aligned by
`chapter-converter`. Field names are as used throughout the tests above
(snake_case, dataclasses, plain attributes for stored data, methods only
for actually-computed values).

```
src/core/gadget/math/softmax.py                              # softmax(values) -> list[float]
src/core/gadget/math/mean_and_std_memory_parameters.py        # MeanAndStdMemoryParameters(z_mean, z_std), .of()
src/core/nextlevelrl/gradient/__init__.py
src/core/nextlevelrl/gradient/gradient_mean_and_log_std.py    # GradientMeanAndLogStd(mean, std), .of(), .clip()
src/core/nextlevelrl/gradient/normal_distribution_gradient_calculator.py
    # NormalDistributionGradientCalculator, SMALLEST_DENOM=1e-2, .of(smallest_denom), .gradient(action,mean,std)->(gm,gls)
src/core/plotting_rl/error_band_moving_average.py             # EXTEND with filter: bool = True

src/chapters/ch10/bandit/domain/agent/agent_bandit.py             # AgentBandit
src/chapters/ch10/bandit/domain/agent/memory_bandit.py            # MemoryBandit
src/chapters/ch10/bandit/domain/agent/agent_parameters_bandit.py  # AgentParametersBandit(z_array_init)
src/chapters/ch10/bandit/domain/environment/action_bandit.py            # ActionBandit enum (.index)
src/chapters/ch10/bandit/domain/environment/environment_bandit.py       # EnvironmentBandit
src/chapters/ch10/bandit/domain/environment/environment_parameters_bandit.py
    # EnvironmentParametersBandit(prob_coin_left_arm, reward_coin), .prob_coin_right_arm()
src/chapters/ch10/bandit/domain/environment/step_return_bandit.py       # StepReturnBandit(reward, is_coin)
src/chapters/ch10/bandit/domain/trainer/experience_bandit.py            # ExperienceBandit(action, step_return)
src/chapters/ch10/bandit/domain/trainer/episode_generator_bandit.py     # EpisodeGeneratorBandit
src/chapters/ch10/bandit/domain/trainer/grad_log_calculator_discrete_actions.py  # calc(index_action, prob_array)
src/chapters/ch10/bandit/domain/trainer/recorder_bandit.py              # RecorderBandit
src/chapters/ch10/bandit/domain/trainer/trainer_bandit.py               # TrainerBandit
src/chapters/ch10/bandit/domain/trainer/trainer_dependencies_bandit.py  # TrainerDependenciesBandit
src/chapters/ch10/bandit/domain/trainer/trainer_parameters_bandit.py    # TrainerParametersBandit(n_episodes, learning_rate)

src/chapters/ch10/cannon/domain/agent/agent_cannon.py             # AgentCannon
src/chapters/ch10/cannon/domain/agent/memory_cannon.py            # MemoryCannon
src/chapters/ch10/cannon/domain/agent/agent_parameters_cannon.py
    # AgentParametersCannon(mean_and_std_init, mean_and_std_min, mean_and_std_max, gradz_mean_max, gradz_std_max)
src/chapters/ch10/cannon/domain/environment/environment_cannon.py       # EnvironmentCannon (spelling fixed, no "envrionment")
src/chapters/ch10/cannon/domain/environment/environment_parameters_cannon.py
    # EnvironmentParametersCannon(wind_resistance_coefficient, speed_init, constant_of_gravity, distance_target)
src/chapters/ch10/cannon/domain/environment/step_return_cannon.py       # StepReturnCannon(reward, distance, angle)
src/chapters/ch10/cannon/domain/trainer/experience_cannon.py            # ExperienceCannon(action, step_return)
src/chapters/ch10/cannon/domain/trainer/episode_generator_cannon.py     # EpisodeGeneratorCannon
src/chapters/ch10/cannon/domain/trainer/grad_log_calculator_continuous_action.py  # .of(trainer_parameters), .grad_log(action, mean_and_std)
src/chapters/ch10/cannon/domain/trainer/recorder_cannon.py              # RecorderCannon
src/chapters/ch10/cannon/domain/trainer/trainer_cannon.py               # TrainerCannon
src/chapters/ch10/cannon/domain/trainer/trainer_dependencies_cannon.py  # TrainerDependenciesCannon
src/chapters/ch10/cannon/domain/trainer/trainer_parameters_cannon.py
    # TrainerParametersCannon(denom_min_grad_log, n_episodes, learning_rate_start, learning_rate_end)

src/chapters/ch10/factory/factory_agent_parameters_bandit.py       # high_left/equal/high_right_probability()
src/chapters/ch10/factory/factory_environment_parameters_bandit.py # REWARD_COIN, HIGH_PROB, MODERATE_PROB, very_high_left/right, high_left/right
src/chapters/ch10/factory/factory_trainer_parameters_bandit.py     # for_test, high_learning_rate_few_epis, low_learning_rate_many_epis, moderate_learning_rate_moderate_epis
src/chapters/ch10/factory/factory_agent_parameters_cannon.py
    # ANGLE_MAX_RAD, INIT_ANGLE_MEAN, INIT_ANGLE_STD, GRADZ_MEAN_MAX, GRADZ_STD_MAX,
    # no_clipping, clip_in_0_and_45_degrees, clip_in_0_and_45_degrees_and_gradient,
    # for_running, for_running_no_mean_clipping, animation
src/chapters/ch10/factory/factory_environment_parameters_cannon.py # create_default
src/chapters/ch10/factory/factory_trainer_parameters_cannon.py     # for_test, for_running, animation

src/chapters/ch10/plotting/measures_bandit.py         # MeasuresBandit(sum_rewards, prob_left, prob_right, grad_log_left, grad_log_right), .get_measures()
src/chapters/ch10/plotting/measures_bandit_enum.py     # MeasuresBanditEnum (see "Deliberate deviations" #1 for GRADLOGRIGHT)
src/chapters/ch10/plotting/measures_cannon.py          # MeasuresCannon(...), .get_measures()
src/chapters/ch10/plotting/measures_cannon_enum.py     # MeasuresCannonEnum (ANGLE/MEAN/STD convert to degrees)
src/chapters/ch10/plotting/error_band_plotter_bandit.py   # plot_error_band_bandit(recorder, measure, n_windows=10, filter=True, ax=None)
src/chapters/ch10/plotting/error_band_plotter_cannon.py   # plot_error_band_cannon(recorder, measure, n_windows=10, filter=True, ax=None)

run/ch10/runner_trainer_bandit.py           # main(n_episodes=100, learning_rate=0.9, n_windows_filtering=10, show=True)
run/ch10/runner_trainer_cannon.py           # main(n_episodes=10000, clip=True, n_windows_filtering=10, show=True)
run/ch10/runner_cannon_distance_plotter.py  # main(n_points=100, show=True)
```

## Unresolved ambiguities carried over from ch10-analysis.md, not resolved here

These are implementation choices for `core-converter`/`chapter-converter`,
not settled by this agent (no test depends on which choice is made,
beyond what's flagged above):

* Whether to literally port `NormDistributionSampler` or reuse/adapt
  `NormalSampler` for `AgentCannon.choose_action()` (see "Sampler
  unification" above).
* Whether `GradientMeanAndLogStd` folds in a separate `MeanAndLogStd`
  payload class or stays a flat `(mean, std)` dataclass -- this agent's
  tests assume the flat/collapsed form (matches `ch10-analysis.md`
  section 4's own suggestion).
