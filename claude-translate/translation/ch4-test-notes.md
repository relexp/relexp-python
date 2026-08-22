# Chapter 4 Test Notes (python-test-writer)

Tests only. No production Python code was written or modified (`src/`,
`run/` are untouched). 31 new test files (29 chapter-4/core test modules
plus 2 `__init__.py` package markers were already covered; see file list
below) were verified to `py_compile` cleanly and to fail pytest
collection **only** with `ModuleNotFoundError` for the not-yet-implemented
`src.core.gridrl.*`, `src.core.gadget.cond`, `src.core.gadget.math.mean_and_std`,
`src.core.learninggadgets`, `src.core.plotting_rl.progress_plotting`,
`src.chapters.ch4.*` and `run.ch4.*` modules -- i.e. the tests are ready
to drive core-converter and chapter-converter, not broken specifications.
Existing `tests/chapters/ch2`, `tests/chapters/ch3` suites (144 tests)
still pass unaffected.

## Java tests translated

* `TestEnvironmentCliff.java` -> `tests/chapters/ch4/test_environment_cliff.py`
  (all 6 cases: valid step shape, N increases y, W clips at the left
  edge, E falls off the cliff with `reward = r_fail + r_move`, S from
  `(10,1)` reaches the goal with `reward = r_goal + r_move`, N at the top
  row stays in place with `reward = r_move` only) plus an environment-name
  check.
* `TestEnvironmentRoad.java` -> `tests/chapters/ch4/test_environment_road.py`
  (all 5 cases, including the two that directly pin the road's
  CONDITIONAL move-reward rule: reaching the terminal state going
  straight pays `reward=0`, but N in the top row still charges the move
  reward even though clipping leaves `y` unchanged).
* `TestTrainerQLearningCliff.java` -> `tests/chapters/ch4/test_trainer_q_learning_cliff.py`.
  Trains a real 1000-episode Q-Learning agent (module-scoped fixture,
  mirroring Java's `@BeforeAll`) and asserts the same `Q(s,a)` values with
  the same absolute tolerances (`LOW_TOL=2`, `HIGH_TOL=3`, via
  `pytest.approx(expected, abs=tol)` -- JUnit's `assertEquals(expected,
  actual, delta)` third argument is an absolute tolerance, translated
  accordingly).
* `TestTrainersRoad.java` -> `tests/chapters/ch4/test_trainers_road.py`.
  Trains QL (100 episodes) and nominally-"Sarsa" (100 episodes) on Road
  and asserts the same values/best-actions with the same tolerances.
  **Preserved literally, and flagged prominently in the file's own
  docstring**: Java's `dependenciesSarsa` is built with
  `AgentQLearningGrid.of(...)`, not `AgentSarsaGrid.of(...)` -- only the
  *trainer* class differs. This is very likely an unintentional Java test
  bug, but per CLAUDE.md the Java reference is authoritative for
  behavior; the test translates what Java actually does, not what the
  variable names suggest it does. Also preserved: the Java test's
  commented-out `(0,0)`/`(1,0)` best-action assertions for "Sarsa" ("may
  fail") are simply omitted, exactly as in Java.
* `TestStartStateSupplierRoadXPos1AnyLane.java` -> `tests/chapters/ch4/test_start_state_supplier_road_x_pos1_any_lane.py`.
  All 4 cases translated directly (`Counter`-based tally replaced with
  plain Python counting; `ConditionalsUtil.executeIfTrue` callback
  indirection has no Python equivalent needed).

## Additional tests added (beyond direct Java translation)

### New `core.gridrl` package tests (chapter 4's bulk of new core work)

* `test_agent_grid_parameters.py`, `test_experience_grid.py`,
  `test_state_action_grid.py`, `test_episode_grid_info.py` -- container
  shape/derived-accessor tests for the new value types.
* `test_state_action_memory_grid.py` -- default-value fallback, `fit`'s
  pre-update-error/learning-rate-scales-only-the-error ordering (mirrors
  the existing `test_state_value_memory_grid.py` coverage of the sibling
  class), and -- the chapter-4-specific addition -- **TD-error clipping**:
  clipping happens to the raw error *before* the learning-rate multiply,
  is symmetric, is a no-op when the error is already within bounds, and
  `fit` raises `ValueError` when `td_max <= 0` (Java's
  `Preconditions.checkArgument(tdMax>0, ...)`).
* `test_action_selector_grid.py` -- epsilon-greedy boundary behavior
  (`prob_random=0` always argmax, `=1` always random), argmax tie-break
  order (first valid action in the informer's declared order, using a
  deliberately non-enum-order informer to make this discriminating), and
  statistical coverage at an intermediate `prob_random`.
* `test_trainer_grid_parameters.py` -- `new_default()`'s exact field
  values, and `dataclasses.replace(...)` as the idiomatic stand-in for
  Java's `@With` wither methods (no bespoke wither methods assumed on the
  dataclass itself).
* `test_trainer_grid_dependencies.py` -- the largest new core test file,
  using hand-written fake agent/environment/start-state-supplier/informer
  doubles (chapter 4's own domain classes don't exist yet). Pins: episode-
  (not step-)indexed learning-rate/prob-random decay, a swap-detecting
  test that `update_agent_memory_from_experience` uses the LEARNING RATE
  schedule and not the prob-random schedule (via deliberately
  distinguishable constant schedules), the terminal+step-cap combined
  loop condition, `reset_before_episode` clearing both the step counter
  and the experience buffer, and `is_correct_environment_names_for_parameters`
  checking all three of agent/trainer-parameters/start-state-supplier
  independently against the environment's name.

### New tests elsewhere in `core`

* `tests/core/gadget/training/test_value_calculator.py` -- all 5 free
  functions, with particular attention to `calculate_target_value`'s
  terminal short-circuit (bootstrap term must play NO role, even if
  nonzero) and that discount scales only the bootstrapped/next-state
  term, never the reward.
* `tests/core/gadget/cond/test_counter.py` -- including the
  verified-against-Java-source quirk that `Counter.empty()` (`maxCount=0`)
  is immediately "exceeded" from construction, not unbounded.
* `tests/core/gadget/math/test_mean_and_std.py` -- `std >= 0` validation,
  including that `std=0` (Road's deterministic-fail-reward variant) is
  explicitly allowed.
* `tests/core/learninggadgets/test_lr_and_prob_rand_decay.py`,
  `test_step_and_epis_counter.py` -- both built from
  `TrainerGridParameters`, confirming the two decay schedules /
  counters are independent (not aliased) and both span `n_episodes`.
* `tests/core/plotting_rl/progress_plotting/test_progress_measures.py`,
  `test_recorder_progress_measures.py`, `test_progress_measures_extractor_grid.py`
  -- the training-time progress-recording stack. The extractor test is
  the most RL-correctness-sensitive of the three: it uses a fake agent
  with deliberately DIFFERENT `read()` (state-action value) and
  `read_value()` (state-best value) outputs to confirm `td_error` and
  `td_best_action` are computed from the correct one of the two and are
  not swappable-and-still-pass.

### New chapter-4 tests

* `test_environment_treasure.py` -- no Java test exists for this
  scenario (ch4-analysis.md section 7 explicitly calls this out); added
  wall-blocking (stepping into a wall falls back to the ORIGINAL state,
  not the clipped candidate), both goal rewards (small=10, big=100, via
  the per-state reward FUNCTION, not a constant -- pinned directly since
  a naive port that assumes all three scenarios use a numeric constant
  would break here), a fail-cell transition, an ordinary open step, and
  `validate_terminal_state`'s raise on a non-terminal state.
* `test_agent_q_learning_grid.py`, `test_agent_sarsa_grid.py` -- isolate
  each agent's `calculate_value_target` in a single call (no training
  loop needed). The centerpiece pair: Q-Learning must bootstrap off the
  MAX over next-state actions even when the experience happens to carry
  an `action_next` (proving it is genuinely off-policy, not just "doesn't
  receive one in practice"); Sarsa must bootstrap off the SPECIFIC
  `action_next`'s value, even when a different action has a strictly
  higher value (proving on-policy behavior, not an accidental argmax).
  Also pins the verified Java quirk that `AgentSarsaGrid`'s
  "action_next present" precondition fires even for a TERMINAL
  experience, whose target would have discarded it anyway.
* `test_trainer_one_step_td_q_learning.py`, `test_trainer_one_step_td_sarsa.py`
  -- the two most important new files in this chapter, since no Java
  test exercises either trainer's loop MECHANICS directly (only through
  full multi-episode convergence runs). Both use a deterministic 1-D
  "corridor" fake environment (x always advances by 1, terminal at a
  configurable x) plus a `_SequenceAgent` fake that returns a distinct,
  identifiable action on each `choose_action` call, so the exact
  per-step call ORDER and which action ends up attached to which
  experience can be asserted precisely:
  - Q-Learning: `choose, fit, choose, fit, choose, fit` (action chosen
    immediately before each step; `action_next` always `None`).
  - Sarsa: `choose, choose, fit, choose, fit, choose, fit` (one extra
    leading choose before the loop) and, critically,
    `experience[i].action_next == experience[i+1].action` for every
    consecutive pair -- the on-policy carry-forward property that is
    THE defining mechanical difference from Q-Learning's loop.
  Both also cover: episode-indexed (not step-indexed) learning-rate/
  prob-random decay: constant within an episode, different across
  episodes; the experience buffer resetting cleanly between episodes
  (not leaking episode N's count into episode N+1); the step-count cap
  terminating an episode when the environment never reaches a terminal
  state; and the documented `TrainerOneStepTdQLearning.of` (validates)
  vs. `TrainerOneStepTdSarsa.of` (does not validate) environment-name
  asymmetry (ch4-analysis.md section 6) -- preserved exactly, not
  "fixed" to add a matching check to Sarsa.
* `test_start_state_suppliers_cliff.py` -- all three Cliff suppliers.
  The `StartStateSupplierCliffXis0RandomY` coverage is the most
  detail-sensitive: reading `RandUtil.getRandomIntNumber`'s exact
  `[min, max)` semantics directly against the Java call
  `getRandomIntNumber(yMinMax.getFirst(), yMinMax.getSecond() - 1)`
  shows the sampled `y` range for Cliff (`yMinMax=(0,3)`) is `{0, 1}`
  ONLY -- excluding BOTH `y=2` and `y=3`, not merely the top row as a
  looser reading of "exclusive upper bound" might suggest. Pinned
  explicitly so a translator doesn't under- or over-restrict the range.
  `StartStateSupplierCliffRandomNotTerminal`'s rejection loop is also
  covered: its sampled x-range (`0..8`) genuinely overlaps the cliff's
  fail states, so the "never returns a terminal state" property is a
  real behavioral guarantee, not vacuously true.
* `test_start_state_suppliers_treasure.py`,
  `test_start_state_supplier_road_most_left_any_lane.py` -- the two
  suppliers actually wired into their respective runners but lacking
  direct Java tests (`StartStateSupplierTreasureMostLeft`,
  `StartStateSupplierRoadMostLeftAnyLane`).
* `test_plotting.py` -- `GridEnvironmentPlotter` (X/T/F/. classification
  on the Treasure grid, chosen because it's the only scenario exercising
  all three non-default classifications), `GridAgentPlotter` (policy/
  value heat maps -- reading Java's `GridAgentPlotter`/`GridPlotHelper`
  source directly confirmed `isNoDecisionCell = isTerminal || isWall`
  applies to BOTH the policy AND the value heat map, not just policy as
  a looser reading of ch4-analysis.md section 8's prose might suggest),
  and `progress_measures_plotter.plot_progress_measure` (RETURN/TD_ERROR
  training curves). The exact XChart error-band smoothing math
  (`ErrorBandData`, `N_WINDOWS=10`) is a chapter-converter judgment call
  to simplify per ch4-analysis.md section 8 -- this file only pins the
  OBSERVABLE contract (x-label "Episode", y-label = the measure's
  description, non-empty plotted data, raises on an empty recorder
  matching Java's `Preconditions.checkArgument(!recorder.isEmpty(), ...)`).
* `test_runner_smoke.py` -- specifies (not yet implemented) `main(...)`
  functions for all four ch4 runners, following the exact precedent of
  `tests/chapters/ch2/test_runner_smoke.py` /
  `tests/chapters/ch3/test_runner_smoke.py`. Return-value contract:
  `(dependencies, trainers, axes)` where `dependencies`/`trainers` expose
  the SAME named fields as the corresponding Java factory's
  `Dependencies`/`Trainers` records, translated to snake_case
  (`qlearning`/`sarsa` for Cliff; `low_exploration`/`high_exploration`
  for Treasure; `ql_high_learning`/`ql_low_learning`/
  `ql_high_learning_disc_d9`/`ql_stochastic_fail_reward` for Road).
  `RunnerPlotterGridEnvironment`'s Java default
  (`INDEX_ENVIRONMENT_TO_SHOW=2` = Treasure, given the Java list order
  `[Road, Cliff, Treasure]`) is preserved as the Python default. The two
  animated runners (`RunnerTrainerRoadAnimation`,
  `RunnerTrainerTreasureAnimation`) are explicitly out of scope, per
  CLAUDE.md and ch4-analysis.md section 2/9, and have no Python runner or
  test.

## Core interfaces assumed (this is the specification for core-converter)

* `core.gridrl.agent_grid_parameters.AgentGridParameters` -- frozen
  dataclass `(environment_name, default_value_state_action,
  discount_factor, td_max)`; `td_max=float("inf")` for "no clipping"
  (Java's `Double.MAX_VALUE`).
* `core.gridrl.experience_grid.ExperienceGrid` -- frozen dataclass
  `(state, action, step_return, action_next: Optional[ActionGrid] =
  None)`, `.of_sars(...)`/`.of_sarsa(...)` factories, `.reward()`,
  `.is_transition_to_terminal()`, `.is_transition_to_fail()`,
  `.state_next()`, `.is_action_next_present()`.
* `core.gridrl.state_action_grid.StateActionGrid` -- frozen (hashable)
  dataclass `(state, action)` + `.of(state, action)`.
* `core.gridrl.action_selector_grid.ActionSelectorGrid` --
  `.of(informer)`, `.choose_action_epsilon_greedy(state, prob_random,
  memory)`.
* `core.gridrl.state_action_memory_grid.StateActionMemoryGrid` --
  `.of(agent_parameters, informer_params)`, `read(state, action)` /
  `read(state_action)`, `get_number_of_fitted_state_actions()`,
  `read_action_values_in_state(state) -> dict[ActionGrid, float]`,
  `get_value_of_best_action(state) -> float`, `fit(state, action,
  value_tar, learning_rate) -> float` (clips the error to `[-td_max,
  td_max]` before the lr update; raises `ValueError` if `td_max <= 0`),
  `write(state_action, value)`.
* `core.gridrl.trainer_grid_parameters.TrainerGridParameters` -- dataclass
  `(environment_name, n_steps_max, n_episodes, n_steps_horizon,
  learning_rate_start_and_end: tuple[float,float],
  prob_random_action_start_and_end: tuple[float,float],
  penalty_action_correction)`, `.new_default()`. Modified via
  `dataclasses.replace(...)`, no bespoke wither methods assumed.
* `core.gridrl.trainer_grid_dependencies.TrainerGridDependencies` -- the
  large stateful bundle; `.of(agent, environment, trainer_parameters,
  start_state_supplier, informer_params)`, `.experiences` exposed
  directly as a public mutable list attribute (matching this codebase's
  established `@Getter`-field-to-public-attribute convention, e.g. ch3's
  `dependencies.memory`/`dependencies.error_list`), plus the full set of
  convenience methods listed in ch4-analysis.md section 4. `CpuTimer`
  is assumed DROPPED (not translated) per ch4-analysis.md's explicit
  judgment call -- no test here exercises a `timer`/`clear_timer`.
* `core.gadget.cond.counter.Counter` -- mutable, `count`/`min_count`/
  `max_count`, `increase()`, `reset()`, `is_exceeded()`/
  `is_not_exceeded()`, `is_below_min_count()`, `.of_max_count(max)`,
  `.empty()`.
* `core.gadget.math.mean_and_std.MeanAndStd` -- frozen dataclass
  `(mean, std)`, `.of(mean, std)` validating `std >= 0`.
* `core.gadget.training.value_calculator` -- free functions
  `calculate_single_step_value`, `calculate_many_steps_value`,
  `calculate_advantage`, `calculate_temporal_difference_error`,
  `calculate_target_value`.
* `core.learninggadgets.lr_and_prob_rand_decay.LrAndProbRandDecay` --
  `(lr_decay, prob_decay)`, `.of(lr_decay, prob_decay)` /
  `.of(trainer_parameters)`.
* `core.learninggadgets.step_and_epis_counter.StepAndEpisCounter` --
  `(step_counter, epis_counter)`, `.of(trainer_parameters)`,
  `n_episodes()`, `n_steps()`.
* `core.plotting_rl.progress_plotting.progress_measures.ProgressMeasures`
  -- dataclass, every field `Optional[...] = None`.
* `core.plotting_rl.progress_plotting.recorder_progress_measures.RecorderProgressMeasures`
  -- `.empty()`, `add(pm)`, `clear()`, `is_empty()`, `measures_list`
  (public attribute), `trajectory(measure_enum) -> list[float]`.
* `core.plotting_rl.progress_plotting.progress_measure_enum.ProgressMeasureEnum`
  -- Enum with a `.description` attribute; `str()` returns the
  description (matches Java's `toString()` override).
* `core.plotting_rl.progress_plotting.progress_measures_extractor_grid.ProgressMeasuresExtractorGrid`
  -- `.of(dependencies)`, `.produce(experiences) -> ProgressMeasures`.
* Chapter 4's own `AgentQLearningGrid`/`AgentSarsaGrid` expose `.memory`
  as a public attribute (mirroring Java's `@Getter` on the `memory`
  field) -- used directly by `test_agent_q_learning_grid.py`/
  `test_agent_sarsa_grid.py` to pre-seed next-state values without
  needing a `fit_memory` round-trip for every setup.
* Chapter 4's trainers (`TrainerOneStepTdQLearning`/`TrainerOneStepTdSarsa`)
  drop the Java `train(animation)` parameter entirely -- `train()` takes
  no arguments -- per ch4-analysis.md section 2/9 ("Animations are not
  required"; `AnimationDummy` is a no-op in every non-animated Java code
  path anyway). `.recorder`/`.dependencies` are public attributes.

## RL correctness -- summary of what is pinned where

* **Off-policy vs. on-policy target** (the chapter's central RL concept):
  `test_agent_q_learning_grid.py`/`test_agent_sarsa_grid.py` isolate the
  target formula itself; `test_trainer_one_step_td_q_learning.py`/
  `test_trainer_one_step_td_sarsa.py` isolate the EPISODE-LOOP MECHANICS
  that produce the experiences each agent's target formula consumes
  (which action gets attached to which experience, and when).
* **TD-error clipping** (Cliff's `sutton()` variant only):
  `test_state_action_memory_grid.py`.
  **Learning-rate/prob-random episode-indexing and the "which schedule
  goes where" swap risk**: `test_trainer_grid_dependencies.py`.
* **Wrong reward timing/shape**: `test_environment_cliff.py`,
  `test_environment_road.py` (the CONDITIONAL move-reward rule), and
  `test_environment_treasure.py` (wall-blocking, per-state goal reward
  function).
* **Failure to reset episodes**: `test_trainer_grid_dependencies.py`
  (`reset_before_episode` clears both the step counter and the
  experience buffer) and both `test_trainer_one_step_td_*.py` files
  (per-episode experience counts don't leak across episodes in an actual
  multi-episode run).

## Unresolved ambiguities / flagged for chapter-converter

1. **`TestTrainersRoad`'s "Sarsa" test doesn't actually use
   `AgentSarsaGrid`** (see "Java tests translated" above) -- translated
   literally per CLAUDE.md; do not "fix" it to use `AgentSarsaGrid`
   without also updating the expected values, since the current expected
   values were derived from Java's actual (QL-agent-driven) behavior.
2. **`TrainerOneStepTdQLearning.of` validates environment names;
   `TrainerOneStepTdSarsa.of` does not** -- a genuine, verified Java
   asymmetry (ch4-analysis.md section 6); both trainer test files assert
   this exactly as-is.
3. **`StartStateSupplierCliffXis0RandomY`'s exact sampled `y` range**
   (`{0,1}` only, excluding both `y=2` and `y=3`) -- see "New chapter-4
   tests" above; double-check this against the final `RandUtil`-equivalent
   translation chosen for `core.foundation.util.rand`, since an
   off-by-one here would silently pass a LOOSER test if the translator
   used `random.randint(y_min, y_max - 1)` instead of `random.randint(y_min,
   y_max - 2)` -- the tests as written will catch this (they assert `2
   not in draws`), but flagging the exact arithmetic here since it's easy
   to get subtly wrong from ch4-analysis.md's prose description alone
   (which says "excludes the top row", a looser claim than what the tests
   enforce).
4. **`CpuTimer` dropped entirely** -- no test exercises a timer/clear_timer
   method on `TrainerGridDependencies`; if core-converter decides to keep
   a no-op timer for closer structural parity with Java, that's
   compatible with these tests (they simply don't touch it either way).
5. **Progress-measure PLOTTING's exact smoothing algorithm** (Java's
   `ErrorBandData`/`N_WINDOWS=10`) is intentionally under-specified in
   `test_plotting.py` -- only the observable contract (labels, non-empty
   data, raise-on-empty) is pinned, per ch4-analysis.md section 8's own
   framing of this as a chapter-converter judgment call.
6. **`StartStateGridSupplierI` vs. `StartStateSupplierGridI`** -- per
   ch4-analysis.md section 4/10, no second Protocol was assumed; all new
   ch4 start-state-supplier tests use plain duck-typed fakes/the real
   suppliers directly and never import a `StartStateGridSupplierI` name.
7. **Runner return-value field names** (`qlearning`/`sarsa`,
   `low_exploration`/`high_exploration`, `ql_high_learning`/...) are
   this test-writer's snake_case translation of Java's exact record field
   names -- a reasonable, well-grounded choice, but chapter-converter
   should treat `test_runner_smoke.py` as the source of truth for these
   names rather than re-deriving them from the Java source independently
   (to avoid a naming mismatch between runner and test).

## File list

Core (`tests/core/...`, 14 new files + `test_episode_grid_info.py` = 15):
`gridrl/test_agent_grid_parameters.py`, `gridrl/test_experience_grid.py`,
`gridrl/test_state_action_grid.py`, `gridrl/test_episode_grid_info.py`,
`gridrl/test_state_action_memory_grid.py`, `gridrl/test_action_selector_grid.py`,
`gridrl/test_trainer_grid_parameters.py`, `gridrl/test_trainer_grid_dependencies.py`,
`gadget/training/test_value_calculator.py`, `gadget/cond/test_counter.py`,
`gadget/math/test_mean_and_std.py`, `learninggadgets/test_lr_and_prob_rand_decay.py`,
`learninggadgets/test_step_and_epis_counter.py`,
`plotting_rl/progress_plotting/test_progress_measures.py`,
`plotting_rl/progress_plotting/test_recorder_progress_measures.py`,
`plotting_rl/progress_plotting/test_progress_measures_extractor_grid.py`
(plus new `__init__.py` package markers under `gadget/cond/`,
`learninggadgets/`, `plotting_rl/`, `plotting_rl/progress_plotting/`).

Chapter 4 (`tests/chapters/ch4/`, 15 new files + `__init__.py`):
`test_environment_cliff.py`, `test_environment_road.py`,
`test_environment_treasure.py`, `test_agent_q_learning_grid.py`,
`test_agent_sarsa_grid.py`, `test_trainer_one_step_td_q_learning.py`,
`test_trainer_one_step_td_sarsa.py`, `test_trainer_q_learning_cliff.py`,
`test_trainers_road.py`, `test_start_state_suppliers_cliff.py`,
`test_start_state_suppliers_treasure.py`,
`test_start_state_supplier_road_most_left_any_lane.py`,
`test_start_state_supplier_road_x_pos1_any_lane.py`, `test_plotting.py`,
`test_runner_smoke.py`.
