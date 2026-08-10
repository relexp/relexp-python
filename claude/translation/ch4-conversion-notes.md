# Chapter 4 Core Conversion Notes (core-converter)

Scope: shared `core` functionality required by chapter 4
(`core.gridrl`'s control/training extensions, `core.foundation.gadget.cond`,
`core.foundation.gadget.math.MeanAndStd`, `core.foundation.gadget.normal_distribution`,
`core.foundation.gadget.training.ValueCalculator`, `core.learninggadgets`,
`core.plotting_rl.progress_plotting`). No chapter-4-specific
(`src/chapters/ch4`, `run/ch4`) production code was written -- that is
the chapter-converter's job. All 30 core-level test files written by
python-test-writer (`tests/core/gridrl/*`, `tests/core/gadget/cond/*`,
`tests/core/gadget/math/test_mean_and_std.py`,
`tests/core/gadget/training/test_value_calculator.py`,
`tests/core/learninggadgets/*`, `tests/core/plotting_rl/progress_plotting/*`)
were treated as the executable spec and were **not modified**.

## New core files created

### `src/core/gridrl/` (extends the chapter-3-established package)

* `agent_grid_parameters.py` -- `AgentGridParameters`, frozen dataclass
  `(environment_name, default_value_state_action, discount_factor,
  td_max)`. `td_max` uses Python's `float("inf")` for Java's
  `Double.MAX_VALUE` "no clipping" sentinel.
* `experience_grid.py` -- `ExperienceGrid`, frozen dataclass `(state,
  action, step_return, action_next: Optional[ActionGrid] = None)` with
  `.of_sars(...)` / `.of_sarsa(...)` factories and derived
  `reward()`/`is_transition_to_terminal()`/`is_transition_to_fail()`/
  `state_next()`/`is_action_next_present()`.
* `state_action_grid.py` -- `StateActionGrid`, frozen (hashable)
  dataclass `(state, action)` + `.of(state, action)`, mirroring
  `StateGrid`'s existing pattern; used as the `StateActionMemoryGrid`
  dict key.
* `episode_grid_info.py` -- `EpisodeGridInfo`, frozen dataclass wrapping
  `experiences`, with `n_experiences()`, `rewards()`, `sum_rewards()`
  (plain `sum()`, no `ListUtil` needed), `n_steps()`.
* `agent_grid.py` -- `AgentGridI` as a `typing.Protocol` (no default
  logic in Java): `choose_action`, `choose_action_no_exploration`,
  `fit_memory`, `calculate_value_target`, `read_value`, `read`,
  `get_number_of_items_in_memory`, plus an `agent_parameters` attribute
  (Java's `getAgentParameters()` getter, exposed as a plain attribute per
  this codebase's established convention).
* `state_action_memory_grid.py` -- `StateActionMemoryGrid`, dict-backed
  `{StateActionGrid: float}` memory. `read(state, action)` supports
  Java's two-overload shape (`state` + `action`, or a single
  `StateActionGrid` with `action=None`) via one method with a default
  parameter -- simpler than replicating Java's overloading. `fit(state,
  action, value_tar, learning_rate)` clips the raw error to `[-td_max,
  td_max]` **before** the learning-rate multiply (`core.util.math_util.clip`,
  reused from chapter 2), and raises `ValueError` when `td_max <= 0`
  (`Preconditions.checkArgument` translated the same way as elsewhere in
  this codebase). Only the 4-arg `fit` form was translated (the
  test-writer's spec documents only that form; Java's 3-arg
  `fit(sa, valueTar, learningRate)` overload is unused by any test and
  was dropped rather than adding ambiguous overload-detection logic).
* `action_selector_grid.py` -- `ActionSelectorGrid.of(informer)`,
  `choose_action_epsilon_greedy(state, prob_random, memory)`: `random.random()
  < prob_random` picks `random.choice(informer.get_valid_actions())`,
  else the **first** valid action (informer's declared order) whose
  value equals `memory.get_value_of_best_action(state)` -- argmax ties
  are broken by informer order, not randomly, matching Java's
  `Stream.filter(...).findFirst()`.
* `trainer_grid_parameters.py` -- `TrainerGridParameters`, a (non-frozen,
  since it's replaced via `dataclasses.replace` rather than mutated)
  dataclass with the 7 Java record fields; Java's two `Pair<Double,
  Double>` fields become plain `tuple[float, float]`. `new_default()`
  matches Java's `newDefault()` values exactly. No bespoke wither
  methods added -- `dataclasses.replace(...)` is the idiomatic
  equivalent of Java's `@With`.
* `trainer_grid_i.py` -- `TrainerGridI` as a `typing.Protocol`
  (`get_recorder`, `get_dependencies`, `train`). Java's
  `train(AnimationGridI animation)` parameter is dropped entirely --
  `train()` takes no arguments, per CLAUDE.md ("Animations are not
  required") and the test-writer's explicit assumption.
* `trainer_grid_dependencies.py` -- `TrainerGridDependencies`, the
  largest new piece: a **mutable** dataclass bundling `agent`,
  `environment`, `trainer_parameters`, `start_state_supplier`,
  `informer_params`, `lr_and_prob_rand_decay`, `counters`, and a public
  mutable `experiences: list[ExperienceGrid]` buffer. `.of(...)` builds
  the derived `LrAndProbRandDecay`/`StepAndEpisCounter` from
  `trainer_parameters`. All of Java's convenience methods used directly
  by the (not-yet-written) trainers' episode loops were translated
  1:1: `get_start_state`, `is_terminal`, `get_nof_episodes`,
  `max_nof_steps`, `is_correct_environment_names_for_parameters`,
  `choose_action`, `learning_rate`, `prob_random`,
  `update_agent_memory_from_experience`,
  `not_terminal_state_and_not_too_many_steps`, `increase_step_counter`,
  `take_action`, `reset_before_episode`, `save_experience_for_recording`,
  `get_progress_measures`. Java's `CpuTimer timer` field/`clear_timer()`
  method were **dropped** (see "Judgment calls" below). Java's
  `StartStateGridSupplierI` parameter type was **not** given a second
  Python Protocol -- the already-translated `StartStateSupplierGridI`
  is structurally identical and satisfies chapter 4's suppliers too (see
  "Discrepancies" below).

### `src/core/gadget/cond/counter.py`

`Counter` -- mutable dataclass (`min_count`, `max_count`, `count`
non-init, defaults to 0). `increase()`, `reset()` (back to 0, not
`min_count`), `is_exceeded()`/`is_not_exceeded()` (`count >= max_count`),
`is_below_min_count()`, `.of_max_count(max)`, `.empty()` (`Counter(0,
0)` -- immediately "exceeded" from construction, a verified-against-Java
quirk preserved exactly).

### `src/core/gadget/math/mean_and_std.py`

`MeanAndStd` -- frozen dataclass `(mean, std)`, `.of(mean, std)`
validating `std >= 0` (raises `ValueError`). Needed by the Road
scenario's fail-reward parameter (chapter-converter's future
`EnvironmentParametersRoad`).

### `src/core/gadget/normal_distribution/normal_sampler.py`

`NormalSampler` -- thin dataclass wrapper around `random.gauss(mean,
std)`, matching Java's `NormalSampler(mean, stdDev).generateSample()`
(`mean + stdDev * random.nextGaussian()`). No test pins this class
directly (it's consumed only by chapter 4's Road environment, not
exercised by any core-level test), but it was translated for structural
parity per ch4-analysis.md's recommendation -- kept genuinely unseeded,
since Road's stochastic-fail-reward variant exists specifically to
demonstrate reward randomness.

### `src/core/gadget/training/value_calculator.py`

Five free functions (Java `@UtilityClass` static methods, no state):
`calculate_single_step_value`, `calculate_many_steps_value`,
`calculate_advantage`, `calculate_temporal_difference_error`,
`calculate_target_value`. `calculate_target_value` short-circuits to the
bare reward on a terminal transition (no bootstrap term at all) and adds
the reward **after** discounting the bootstrapped value -- this is the
exact function both (future) `AgentQLearningGrid.calculate_value_target`
and `AgentSarsaGrid.calculate_value_target` will call.

### `src/core/learninggadgets/` (new package)

* `lr_and_prob_rand_decay.py` -- `LrAndProbRandDecay(lr_decay,
  prob_decay)`, both `LogarithmicDecay` instances (reused as-is from
  chapter 3, `src/core/gadget/math/logarithmic_decay.py`). `.of(...)`
  supports both Java overloads: two decays directly, or a single
  `TrainerGridParameters` (detected via `isinstance`), building both
  schedules with `time_end = trainer_parameters.n_episodes` -- i.e. both
  span the full **episode** count, not the step count.
* `step_and_epis_counter.py` -- `StepAndEpisCounter(step_counter,
  epis_counter)`, both `Counter`s capped via `Counter.of_max_count(...)`
  from `n_steps_max`/`n_episodes` respectively. `n_steps()`/`n_episodes()`
  read the underlying counts.

### `src/core/plotting_rl/progress_plotting/` (new package)

This is **training-time infrastructure populated inside the trainer's
episode loop**, not cosmetic plotting-only code (ch4-analysis.md section
4/8/10) -- it belongs in `src/core` regardless of where the chapter's
*plotting* (heat-map/error-band chart) code ends up.

* `progress_measures.py` -- `ProgressMeasures`, a plain (non-frozen)
  dataclass with all 9 fields `Optional[...] = None`. Chapter 4 only
  ever sets `sum_rewards`/`n_steps`/`td_error`/`td_best_action`; the rest
  are for later chapters' gradient-based agents.
* `progress_measure_enum.py` -- `ProgressMeasureEnum`, a Python `Enum`.
  **Important fix vs. a naive translation**: Java's `TD_ERROR` and
  `TD_BEST_ACTION` members share the exact same `description` string
  ("TD error"). Using that description directly as the Python Enum
  *value* would make Python treat the second member as an **alias** of
  the first (collapsing two genuinely distinct measures into one, since
  Python enums alias members with equal values) -- this would have
  silently broken `RecorderProgressMeasures.trajectory(TD_BEST_ACTION)`.
  Fixed by using `(member_name, description)` tuples as the values (so
  they compare unequal) and exposing `description` as a separate
  per-member attribute via `__init__`. `__str__` returns `description`,
  matching Java's `toString()` override (verified by
  `test_recorder_progress_measures.py::test_progress_measure_enum_descriptions_are_used_as_the_display_string`).
* `recorder_progress_measures.py` -- `RecorderProgressMeasures`, mutable
  dataclass wrapping `measures_list: list[ProgressMeasures]`. `.empty()`,
  `add(pm)`, `clear()`, `is_empty()`, `trajectory(measure) -> list[float]`
  (dict-of-lambdas lookup per `ProgressMeasureEnum` member, raising
  `ValueError` for an unrecognized key -- translates
  `Preconditions.checkArgument`).
* `progress_measures_extractor_grid.py` -- `ProgressMeasuresExtractorGrid.of(dependencies)`,
  `.produce(experiences) -> ProgressMeasures`. For each experience:
  `td = abs(agent.calculate_value_target(e) - agent.read(e.state,
  e.action))`, `td_best_action = abs(value_target -
  agent.read_value(e.state))`; both lists are averaged via
  `statistics.mean` (raises `statistics.StatisticsError`, a `ValueError`
  subclass, on an empty list -- matching Java's
  `ListUtil.findAverage(...).orElseThrow()`). `sum_rewards`/`n_steps`
  come from `EpisodeGridInfo.of(experiences)`. Takes a `TYPE_CHECKING`-only
  import of `TrainerGridDependencies` to avoid a runtime circular import
  (`trainer_grid_dependencies.py` imports this module at module scope
  for `get_progress_measures()`).

## Existing core functionality reused (not re-translated)

`ActionGrid`, `EnvironmentGridI`, `InformerGridParamsI`,
`StartStateSupplierGridI`, `StateGrid`, `StepReturnGrid`,
`LogarithmicDecay`, `src.core.util.math_util.clip` -- all reused
directly from chapters 2/3, no changes.

## Judgment calls (per ch4-analysis.md's flagged decisions)

* **`CpuTimer` dropped entirely**, not translated. Purely a wall-clock
  logging/instrumentation concern with no RL-behavioral role; no test
  (core or chapter-4) exercises a `timer`/`clear_timer` method on
  `TrainerGridDependencies`. If a later chapter's tests require it, it
  can be added then.
* **No second `StartStateGridSupplierI` Protocol added.** Java has two
  structurally-identical interfaces (`StartStateSupplierGridI`, used by
  chapter 3; `StartStateGridSupplierI`, used exclusively by chapter 4).
  Python's existing `StartStateSupplierGridI` Protocol already
  structurally accepts every chapter-4 start-state supplier (duck
  typing), so it is reused as-is for `TrainerGridDependencies`'
  `start_state_supplier` field rather than introducing a duplicate type.
  This is a **Java-internal inconsistency**, not a Python translation
  gap -- flagged per CLAUDE.md's "report the inconsistency" guidance.
* **`StateActionMemoryGrid.fit`/`.read` only translate the 4-arg
  `(state, action, ...)` overload plus a `read(sa)` single-arg
  convenience**, not a full multi-overload surface -- Java's 3-arg
  `fit(sa, valueTar, learningRate)` overload has no test coverage and
  was dropped rather than adding ambiguous positional-argument
  detection logic to guess which overload was intended.

## Discrepancies / inconsistencies found and preserved as-is

* **`ProgressMeasureEnum.TD_ERROR` and `TD_BEST_ACTION` share the same
  Java `description` ("TD error")** -- a genuine Java-side naming
  collision (not a bug per se, since Java enum members are distinguished
  by identity regardless of `toString()` output, but a real trap for a
  naive Python port, as detailed above). Preserved (both members still
  independently exist, both still display as "TD error" when `str()`'d)
  but required a values-encoding fix to avoid Python's value-based
  member aliasing from silently merging them.
* **`Counter.empty()` is immediately "exceeded"** (`max_count=0`), not
  unbounded -- confirmed directly against the Java source and preserved
  exactly, matching ch4-analysis.md section 10's flag. Only matters if
  `empty()` is ever reused as a step/episode cap rather than a plain
  diagnostic tally (its only current use, in a future
  `TestStartStateSupplierRoadXPos1AnyLane` port, never calls
  `is_exceeded()`).
* **`TrainerGridDependencies.choose_action`/`update_agent_memory_from_experience`
  swap risk.** Java's `chooseAction(s, ei)` passes
  `probRandomDecay().calcOut(ei)` to the agent, while
  `updateAgentMemoryFromExperience(e, ei)` passes `lrDecay().calcOut(ei)`
  to `agent.fitMemory` -- easy to accidentally swap in translation. Both
  were verified against
  `tests/core/gridrl/test_trainer_grid_dependencies.py`'s
  deliberately-distinguishable-constant-schedule tests, which pass.

## Test run results

```
cd C:/PythonCode/relexp-python && python -m pytest tests/core -q
```

**170 passed, 0 failed.**

```
cd C:/PythonCode/relexp-python && python -m pytest tests --ignore=tests/chapters/ch4 -q
```

**314 passed, 0 failed** (confirms no regressions to chapters 2/3 or the
shared core suite).

```
cd C:/PythonCode/relexp-python && python -m pytest tests/chapters/ch4 -q
```

All 14 chapter-4 test files that import chapter-4 production code fail
collection with exactly `ModuleNotFoundError: No module named
'src.chapters.ch4'` -- i.e. every remaining failure is scoped to
not-yet-written `src/chapters/ch4`/`run/ch4` code, which is the
chapter-converter's job, not core-converter's. No core-level import
failure remains anywhere in `tests/chapters/ch4`.

## Unresolved dependencies for chapter-converter

* `src/chapters/ch4/domain/agent/{agent_q_learning_grid,agent_sarsa_grid}.py`,
  `src/chapters/ch4/domain/trainer/{trainer_one_step_td_q_learning,trainer_one_step_td_sarsa}.py`,
  and all three scenarios' `implem/`/`factory/`/`start_state_suppliers/`
  modules, plus `run/ch4/*.py` -- none of this was written here, per
  core-converter's scope ("do not translate unrelated core code" /
  chapter-specific code is chapter-converter's responsibility). All the
  core building blocks these depend on (`AgentGridI`, `AgentGridParameters`,
  `ExperienceGrid`, `StateActionGrid`, `ActionSelectorGrid`,
  `StateActionMemoryGrid`, `TrainerGridParameters`, `TrainerGridI`,
  `TrainerGridDependencies`, `EpisodeGridInfo`, `Counter`, `MeanAndStd`,
  `NormalSampler`, `ValueCalculator`, `LrAndProbRandDecay`,
  `StepAndEpisCounter`, `ProgressMeasures`/`RecorderProgressMeasures`/
  `ProgressMeasureEnum`/`ProgressMeasuresExtractorGrid`) now exist and
  are fully test-covered.

---

# Chapter 4 Chapter Conversion Notes (chapter-converter)

Scope: `src/chapters/ch4/*` (domain agents/trainers, the three scenarios'
environments/informers/factories/start-state suppliers, plotting) and
`run/ch4/*` (the four non-animated runners). All core dependencies were
already complete and fully tested by core-converter (see above); nothing
in `src/core` was modified. `tests/chapters/ch4/*` were treated as the
executable spec and were **not modified**.

## Files created

**Domain** (`src/chapters/ch4/domain/`):
`agent/agent_q_learning_grid.py`, `agent/agent_sarsa_grid.py`,
`trainer/trainer_one_step_td_q_learning.py`,
`trainer/trainer_one_step_td_sarsa.py`. Both trainers drop Java's
`train(animation)` parameter entirely (`train()` takes no arguments), per
CLAUDE.md and the already-agreed judgment call. `TrainerOneStepTdQLearning.of`
validates `dependencies.is_correct_environment_names_for_parameters()`
(raises `ValueError`); `TrainerOneStepTdSarsa.of` does not -- this
genuine Java asymmetry is preserved exactly, not "fixed."

**Cliff Walk** (`src/chapters/ch4/implem/cliff_walk/`):
`core/environment_parameters_cliff.py`, `core/informer_cliff.py`,
`core/environment_cliff.py`, `factory/factory_environment_parameters_cliff.py`,
`factory/agent_grid_parameters_factory_cliff.py`,
`factory/trainer_parameters_factory_cliff.py`,
`factory/cliff_runner_factory.py`, `start_state_suppliers.py` (all 3
suppliers in one module, following ch3's precedent for a small enough
group of classes).

**Treasure** (`src/chapters/ch4/implem/treasure/`):
`core/environment_parameters_treasure.py`, `core/informer_treasure.py`,
`core/environment_treasure.py`,
`factory/environment_parameters_treasure_factory.py` (Java class name
typo "Factor" not carried into the Python module name, per
ch4-analysis.md section 9), `factory/factory_agent_grid_parameters_treasure.py`,
`factory/factory_trainer_parameters_treasure.py`,
`factory/treasure_runner_factory.py`, `start_state_suppliers.py` (all 3).

**Blocked Road Lane** (`src/chapters/ch4/implem/blocked_road_lane/`):
`core/environment_parameters_road.py`, `core/informer_road_params.py`,
`core/environment_road.py`,
`factory/factory_environment_parameters_road.py`,
`factory/agent_grid_parameters_factory_road.py`,
`factory/trainer_parameters_factory_road.py`,
`factory/road_runner_factory.py`, `start_state_suppliers.py` (both 2).

**Plotting** (`src/chapters/ch4/plotting/`): `grid_environment_plotter.py`
(static X/T/F/. layout heat map), `grid_agent_plotter.py` (policy arrow
heat map + rounded state-value heat map), `progress_measures_plotter.py`
(smoothed RETURN/TD-error training curves), `grid_plot_show_and_save.py`
(the common post-training 4-axes-per-variant step every runner calls).
Kept chapter-local (not `src/core/plotting`), matching ch3's precedent
and ch4-analysis.md section 8/10's recommendation -- no later chapter
reuses `GridAgentPlotter`/`GridPlotHelper` directly in the Java source.

**Runners** (`run/ch4/`): `runner_plotter_grid_environment.py`,
`runner_trainers_cliff.py`, `runner_trainer_treasure.py`,
`runner_trainer_road.py`. The two animated runners
(`RunnerTrainerRoadAnimation`, `RunnerTrainerTreasureAnimation`) have no
Python equivalent, per CLAUDE.md ("Animations are not required"). Each
`main()` follows the ch2/ch3 convention: overridable `n_episodes`
(defaulting to Java's hard-coded book-scale value) and `show: bool =
True`, returning `(dependencies, trainers, axes)`.

## Important Python-specific decisions

* **Exclusive-upper-bound random sampling.** Java's
  `RandUtil.getRandomIntNumber(minInclusive, maxExclusive)` samples
  `[minInclusive, maxExclusive)`. Translated as `random.randrange(min,
  max)` called with the SAME two arguments Java passes (e.g. Cliff's
  `StartStateSupplierCliffXis0RandomY` calls
  `random.randrange(y_min, y_max - 1)`, matching Java's
  `getRandomIntNumber(yMin, yMax-1)` exactly), not a naively-adjusted
  `randint`. Verified against `RandUtil.java`'s actual implementation
  (`(int)((Math.random()*(max-min))+min)`).
* **Runner-testability parameterization of the three `*RunnerFactory.produce_dependencies()`
  functions.** Java's factories take no arguments (episode counts are
  hard-coded via chained `TrainerParametersFactory*` calls). Following
  ch3's `evaluator_dependencies_factory.produce(n_fits)` precedent, each
  Python `produce_dependencies(n_episodes=<book-scale-default>)` applies
  the override to the trainer parameters **before** building
  `TrainerGridDependencies.of(...)`, so the derived learning-rate/
  prob-random `LogarithmicDecay` schedules' `time_end` stays consistent
  with the actual number of episodes trained -- overriding `n_episodes`
  *after* construction (e.g. via a second `dataclasses.replace` on
  `trainer_parameters` alone) would leave the decay schedule's `time_end`
  silently mismatched.

## Discrepancy found and preserved as-is (new, beyond what analysis/test-notes flagged)

* **`RoadRunnerFactory`'s `qlLowLearning` variant does not actually train
  with a low/constant learning rate.** Verified directly against
  `TrainerGridDependencies.java`: `TrainerGridDependencies` is a Java
  `record` with `@With` (Lombok witheer methods = shallow, field-only
  replacement via the canonical constructor, no recomputation of derived
  fields). `RoadRunnerFactory.produceDependencies()` builds
  `qlLowLearning` as `baseDep.withTrainerParameters(trainerParamsLowLearnHighExp)`
  -- this swaps ONLY the `trainerParameters` field. `lrAndProbRandDecay`
  (built once, from `baseDep`'s HIGH-learning trainer parameters, inside
  the original `TrainerGridDependencies.of(...)` call that produced
  `baseDep`) is NOT recomputed. Since the trainer's episode loop reads
  the learning rate/prob-random values used during training exclusively
  through `lrAndProbRandDecay` (via `choose_action`/
  `update_agent_memory_from_experience`), the "low learning" variant is,
  in both the Java reference and this faithful Python translation,
  actually trained with the SAME high-to-low learning-rate decay schedule
  as the "high learning" variant -- only its `.trainer_parameters`
  attribute (read by `get_nof_episodes()`/env-name validation) reflects
  the low-learning config. This is very likely an unintentional bug in
  the Java book code (the intent is clearly to compare high vs. low
  learning rates), but per CLAUDE.md the Java reference is authoritative
  for behavior. `road_runner_factory.py` reproduces this exactly via
  `dataclasses.replace(base_dep, trainer_parameters=...)` (Python's
  idiomatic wither-equivalent, which has the identical shallow-copy
  semantics as Java's `@With`) -- documented at length in that module's
  docstring and in `run/ch4/runner_trainer_road.py`'s docstring so a
  future reader does not mistake the flat "high" vs. "low" learning
  curves for a translation error. No existing test (Java or the
  translated Python) pins the actual numeric effect of this quirk, so it
  does not show up as a test failure either way -- it only affects
  `RunnerTrainerRoad`'s "low learning" plot's shape, which is exactly
  where a book reader would eventually notice it.
* This same shallow-copy behavior is harmless for the other three `.with*`-derived
  variants in this chapter (`CliffRunnerFactory`'s `sarsa` variant only
  swaps `agent`; `RoadRunnerFactory`'s `qlHighLearningDiscD9`/
  `qlStochasticFailReward` only swap `agent`/`environment` respectively,
  both of which are read directly rather than through the shared decay
  schedule) -- confirmed by re-reading each factory's Java source line by
  line before translating.

## Test run results

```
cd C:/PythonCode/relexp-python && python -m pytest tests/chapters/ch4 -q
```

**132 passed, 0 failed** (30 test files: 15 already covered by
core-converter's `tests/core/*` run, plus this session's full run of all
15 `tests/chapters/ch4/*.py` files, including the two real multi-episode
convergence tests, `test_trainer_q_learning_cliff.py` (1000 episodes) and
`test_trainers_road.py` (100 episodes x2), and all 10 runner smoke tests
in `test_runner_smoke.py`).

```
cd C:/PythonCode/relexp-python && python -m pytest tests -q
```

**446 passed** across 3 repeated full-suite runs (no regressions to
chapters 2/3 or `tests/core`). One single run produced 1 failure in
`test_trainer_q_learning_cliff.py::test_moving_to_a_non_terminal_state_learns_the_expected_value[5-2-\u2192-3.0]`
(`-2.30` vs. expected `3.0 +/- 3`, i.e. just outside the `HIGH_TOL=3`
absolute tolerance) -- reproduced 0/3 times on immediate reruns (both of
the full suite and of the file in isolation). This is expected,
documented statistical flakiness inherent to the test design (real,
unseeded epsilon-greedy training with generous-but-finite tolerances,
exactly mirroring Java's own test, which has the identical property) --
not a translation bug, and per CLAUDE.md not something to "fix" by
widening the tolerance further (that would just be hiding the same
Java-inherited flakiness, not a real fix).

## Unresolved problems

None. All 132 chapter-4 tests pass; all core dependencies were already
complete; the one new discrepancy found (`qlLowLearning`'s stale decay
schedule) is a faithfully-preserved Java behavior, not a Python
translation gap, and is documented above and in the affected source
files' docstrings.
