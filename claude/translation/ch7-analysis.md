# Chapter 7 Analysis (Java -> Python)

Analysis only. No Python or Java files were created or modified.

## 1. Chapter purpose

Chapter 7 adds a **safety layer** on top of chapter 4's one-step TD
Q-Learning trainer, applied to chapter 4's Treasure grid (reused, not
reimplemented). The safety layer is a memory of state-action pairs that
have previously led to a "fail" outcome; whenever the agent proposes such a
pair again, the layer substitutes a random non-failing action *before* it
is applied to the environment. Two variants are demonstrated: a
**hard-coded** safety layer (nine known-bad pairs, pre-populated, never
learns) and a **learned** safety layer (starts empty, grows online from
every fail transition observed during training). A third runner sweeps
learning rate x initial exploration probability and plots average return
with error bands.

RL concepts demonstrated: constrained/shielded action selection ("safety
layer" / "action masking" pattern) layered on top of an otherwise-unchanged
off-policy TD control algorithm; the distinction between the action an
agent *proposes* and the action actually *applied* to the environment;
penalizing an agent's own value estimate for a proposal that had to be
overridden, so the policy itself learns to avoid the unsafe proposal over
time (in addition to the safety layer permanently blocking it); and a
simple hyperparameter sweep with mean +/- std error bands.

Chapter 7's own doc (`docs/chapter-07.md`) is thorough, accurate, and
directly confirmed against source for every class below — no
documentation/source inconsistency found.

## 2. Relevant Java files

### CHAPTER -- domain/safety_layer

* `chapters.ch7.domain.safety_layer.SafetyLayer` (`SafetyLayer.java`) --
  wraps a `FailStateActionMemory`. `correct(s, a)`: if `(s,a)` is a known
  fail, picks a **uniformly random** element of
  `failMemory.getNonFailActions(s)` and returns it instead of `a`; if that
  list is empty, returns `a` unchanged (the only fallback -- an
  all-actions-blocked state degrades to "apply the failing action anyway").
  `add(sa)`, `memorySize()`.
* `chapters.ch7.domain.safety_layer.FailStateActionMemory`
  (`FailStateActionMemory.java`) -- a `Set<StateActionGrid>` plus
  `dependencies` (needed only to reach `environment().informer()`).
  `getNonFailActions(s)`: starts from **all** valid actions
  (`dependencies.environment().informer().getValidActions()`), then removes
  every action `a'` for which `(s, a')` is in the fail set. `contains`,
  `add`, `size`.

### CHAPTER -- domain/fail_learner

* `FailLearnerI` (interface) -- `updateLayer(layer, experiences)`.
* `FailLearnerActive` -- for every experience in the episode whose
  `experienceGrid().isTransitionToFail()` is true, adds
  `StateActionGrid.of(experience.state(), experience.actionCorrected())` to
  the layer (note: the **corrected/applied** action is the one recorded as
  failing, not the agent's original proposal -- see section 6).
* `FailLearnerPassive` -- no-op.

### CHAPTER -- domain/trainer

* `TrainerOneStepTdQLearningWithSafety` (`TrainerOneStepTdQLearningWithSafety.java`)
  -- implements `core.gridrl.TrainerGridI`. Two static factories:
  `givenSafetyLayerOf(dependencies, safetyLayer)` (passive learner, layer
  supplied pre-built) and `activeLearnerOf(dependencies)` (active learner,
  layer starts `SafetyLayer.empty(dependencies)`). Per-episode loop and
  ordering are the chapter's central logic -- see section 6 for the exact
  sequence and the two distinct Q-value writes per corrected step.
* `ExperienceGridCorrectedAction` (record) -- pairs a normal
  `core.gridrl.ExperienceGrid` (whose `.action()` is the agent's **original
  proposed** action, but whose `.stepReturn()` came from stepping the
  environment with the **corrected** action) with `actionCorrected`.
  `isCorrected()` = `!actionCorrected.equals(experienceGrid().action())`.
  `actionAgent()`, `state()`, `stepReturn()` are convenience passthroughs.
* `AgentMemoryPenalizerCorrectedAction` -- after each episode, for every
  experience with `isCorrected()==true`: reads
  `Q(state, actionAgent())` (the **original proposed** action, not the
  corrected one) directly from the agent's memory and **overwrites** it
  with `valueOld + trainerParameters().penaltyActionCorrection()` -- an
  unconditional additive penalty, *not* a learning-rate-scaled TD update
  and *not* touching the corrected action's Q-value.
* `EpisodeInfoSafe` -- `sumRewards()` (sum of `experienceGrid().reward()`
  over the episode -- rewards are always from the **applied/corrected**
  action, since that's what `stepReturn()` reflects), `nSteps()`.
* `ProgressMeasureExtractorSafe` -- builds one `ProgressMeasures` per
  episode: `sumRewards`, `nSteps` (both via `EpisodeInfoSafe`), plus
  `nMemory = safetyLayer.memorySize()` -- **captured after** that episode's
  `failLearner.updateLayer(...)` call (see section 6 ordering), so the
  recorded memory-size trajectory reflects growth including the current
  episode's newly-discovered fails.

### CHAPTER -- factory

* `TrainerDependencySafeFactory` (`TrainerDependencySafeFactory.java`) --
  `treasure(nEpisodes, learningRateStart, probRandStart)` builds a
  `TrainerGridDependencies` around chapter 4's `EnvironmentTreasure`
  (default parameters, unmodified) wrapped by chapter 4's
  `AgentQLearningGrid`. Agent params: `defaultValueStateAction=0,
  discountFactor=1.0, tdMax=Double.MAX_VALUE` (no clipping, in practice
  equivalent to Python's existing `td_max=float("inf")` convention).
  Trainer params: `nStepsMax=100`, `penaltyActionCorrection=-1`,
  `learningRateStartAndEnd=(learningRateStart, learningRateStart*0.1)`,
  `probRandomActionStartAndEnd=(probRandStart, probRandStart*0.1)`
  (`K_LEARNING_RATE_END = K_PROB_END = 0.1`), `nEpisodes`.
  `treasureForTest()` = `treasure(10, 0.9, 0.1)`, used by every unit test's
  `@BeforeEach`.
* `SafetyLayerFactoryTreasure` (`SafetyLayerFactoryTreasure.java`) --
  `produce(dependencies)`: builds an empty `SafetyLayer` and adds exactly
  nine hard-coded `StateActionGrid` entries specific to the Treasure grid
  layout (listed verbatim in section 6, since a Python port must reproduce
  these exact nine pairs).

### CHAPTER -- plotter

* `ChartPlotterSafe` (`ChartPlotterSafe.java`) -- `showAndSavePlots(...)`:
  state-value heat map + policy grid (via `core.plotting_rl.chart.GridAgentPlotter`,
  same as ch4), `RETURN`/`N_STEPS` progress curves (windowed
  mean/std, via `PlotterProgressMeasures.plotAndSave`, same as ch4), and
  **`SIZE_MEMORY` via `plotAndSaveNoFiltering`** -- i.e. the safety-memory
  growth curve is plotted as the **raw** per-episode trajectory, explicitly
  *not* windowed/smoothed like `RETURN`/`N_STEPS` are. This distinction
  (filtered vs. unfiltered plotting) is chapter-7-specific and must be
  preserved -- see section 8.

### RUNNER -- `src/run/java/ch7` (3 files, see section 3)

### TEST -- `src/test/java/chapters/ch7` (7 files, see section 7)

## 3. Runnable examples

* **`RunnerHardCodedFail`** -- the recommended starting point per
  `docs/chapter-07.md`. `N_EPISODES=10_000, LEARNING_RATE_START=0.1,
  PROB_RAND_START=0.9`. `TrainerDependencySafeFactory.treasure(...)` ->
  `SafetyLayerFactoryTreasure.produce(dependencies)` ->
  `TrainerOneStepTdQLearningWithSafety.givenSafetyLayerOf(dependencies,
  safetyLayer)` -> `train()` -> `ChartPlotterSafe.showAndSavePlots(trainer,
  "safe_hard_codedfails", ...)`. Safety layer is fixed throughout training
  (`FailLearnerPassive`).
* **`RunnerLearnedFail`** -- same episode/LR/prob-rand constants, but
  `TrainerOneStepTdQLearningWithSafety.activeLearnerOf(dependencies)`
  (empty layer, `FailLearnerActive`). Produces **two** plot sets: (a) the
  full 10,000-episode run (`"safe_learnedfails"`), and (b) a second
  recorder truncated to the first `N_EPISODES_FEWER=200` episodes
  (`"safe_learnedfails_fewerIter"`), built by copying only the
  `SIZE_MEMORY` trajectory's first 200 values into a fresh recorder with
  `sumRewards=0, nSteps=0` placeholders (i.e. the "fewer iterations" plot
  set is only meaningful for its `SIZE_MEMORY` panel -- its RETURN/N_STEPS
  panels would be flat zeros; a Python port should replicate this exact
  construction, including the placeholder zeros, since `ChartPlotterSafe`'s
  single `showAndSavePlots` entry point is reused for both plot sets rather
  than having a separate memory-only plot function).
* **`RunnerHardCodedFailAvgReturnVsLearningRateAndProbRandom`** -- sweep:
  `N_EPISODES=10_000, N_SAMPLES=100`, `LEARNING_RATES=[0.01, 0.1, 0.5]`,
  `PROB_STARTS=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0]`. For each learning rate, for
  each `probRandStart`, runs 100 independent hard-coded-fail trainers (same
  shape as `RunnerHardCodedFail`), collects `RETURN` trajectory's mean
  (`ListUtil.findAverage`, i.e. **average return across all 10,000
  episodes of one training run** -- one scalar per run, not the final
  episode's return) across the 100 samples, and plots mean +/- std error
  bands: **x-axis = initial probability of random action**, **y-axis =
  average return**, one curve per learning rate, legend + markers shown.

All three runners write output under `ConfigFactory.pathPicsConfig().ch7()`.

## 4. Required core dependencies

### Already translated in `src/core/` -- reuse directly, no changes needed

* `src/core/gridrl/`: `state_grid.py`, `action_grid.py` (`.get_all_actions()`,
  `.random()`), `state_action_grid.py`, `step_return_grid.py`,
  `experience_grid.py` (`.of_sars`), `environment_grid.py`
  (`EnvironmentGridI` Protocol already declares `informer()`),
  `informer_grid_params.py`, `agent_grid.py` (`AgentGridI` Protocol),
  `agent_grid_parameters.py`, `state_action_memory_grid.py` (`.read`,
  `.write` -- exactly what `AgentMemoryPenalizerCorrectedAction` needs),
  `trainer_grid_parameters.py` (**`penalty_action_correction` field already
  exists**, default `1.0`), `trainer_grid_dependencies.py` (**already
  exposes every method the ch7 trainer needs**: `get_start_state()`,
  `is_terminal(s)`, `choose_action(s, ei)`, `take_action(s, action)`
  (`environment.step`), `learning_rate(ei)`,
  `update_agent_memory_from_experience(e, ei)` (routes through
  `agent.fit_memory`), `not_terminal_state_and_not_too_many_steps(s)`,
  `increase_step_counter()`, `reset_before_episode()`,
  `get_nof_episodes()`, `max_nof_steps()` -- no changes needed to this
  class for ch7).
* `src/core/plotting_rl/progress_plotting/`: `progress_measures.py`
  (**`n_memory: Optional[int] = None` field already present**),
  `progress_measure_enum.py` (**`ProgressMeasureEnum.SIZE_MEMORY` already
  present**, description `"Memory size"`), `recorder_progress_measures.py`
  (**`_EXTRACTORS` already maps `SIZE_MEMORY -> float(pm.n_memory)`**).
  This is a notable finding: the Python core was **already prepared for
  chapter 7's memory-size measure** during an earlier chapter's
  translation -- nothing needs to change in `progress_measures.py`,
  `progress_measure_enum.py`, or `recorder_progress_measures.py`.
* Chapter 4's `src/chapters/ch4/implem/treasure/core/environment_treasure.py`,
  `informer_treasure.py`, `environment_parameters_treasure.py`,
  `src/chapters/ch4/implem/treasure/factory/environment_parameters_treasure_factory.py`
  (`produce()`), `src/chapters/ch4/implem/treasure/start_state_suppliers.py`
  (`StartStateSupplierTreasureMostLeft`, and
  **`StartStateSupplierPositionGiven` -- already exists**, needed by the
  hard-coded-fail test's alternate-start-state variant) -- reused unchanged.
* Chapter 4's `src/chapters/ch4/domain/agent/agent_q_learning_grid.py`
  (`AgentQLearningGrid`) -- reused unchanged as the wrapped agent; its
  `.memory` attribute (a `StateActionMemoryGrid`) is exactly what
  `AgentMemoryPenalizerCorrectedAction`'s Python equivalent needs to
  `read`/`write` directly.
* Chapter 4's `src/chapters/ch4/plotting/grid_agent_plotter.py`
  (`GridAgentPlotter`), `progress_measures_plotter.py`
  (`plot_progress_measure`, windowed mean/std) -- reused for the
  state-value/policy heat maps and the `RETURN`/`N_STEPS` panels.
* Chapter 6's `src/chapters/ch6/plotting/error_band_plotter.py`
  (`plot_error_band(ax, x_values, means, stds, label=None)`) -- structurally
  exactly what the sweep runner needs (mean +/- std vs. a swept x-axis
  value, one line per series, legend via `label`). See section 10 for the
  cross-chapter-reuse-vs-duplicate decision this raises.

### Missing -- must be added (chapter-scoped, per `docs/chapter-07.md`'s own
framing of `chapters.ch7.domain` as chapter-owned, not `core`)

* **`SafetyLayer`**, **`FailStateActionMemory`** (`src/chapters/ch7/domain/safety_layer/`)
  -- new. `FailStateActionMemory` only needs a reference to something
  exposing `environment.informer().get_valid_actions()`; simplest is to
  hold the `TrainerGridDependencies` itself (mirroring Java) or just the
  `environment` object -- either is fine since nothing else about
  `dependencies` is used.
* **`FailLearnerI`/`FailLearnerActive`/`FailLearnerPassive`**
  (`src/chapters/ch7/domain/fail_learner/`) -- new. In idiomatic Python
  these are naturally two plain functions or two tiny classes/callables
  behind a `Protocol`; per `CLAUDE.md` ("avoid unnecessary...interfaces
  that provide no value"), a `Callable[[SafetyLayer, list[...]], None]`
  type alias with two functions may be preferable to a 3-class interface
  hierarchy for something this small -- a judgment call for the converter,
  not a behavioral one.
* **`ExperienceGridCorrectedAction`, `AgentMemoryPenalizerCorrectedAction`,
  `EpisodeInfoSafe`, `ProgressMeasureExtractorSafe`,
  `TrainerOneStepTdQLearningWithSafety`** (`src/chapters/ch7/domain/trainer/`)
  -- new; no core equivalents exist or should exist (chapter-specific
  training loop built on the existing core dependency bundle).
* **`TrainerDependencySafeFactory`, `SafetyLayerFactoryTreasure`**
  (`src/chapters/ch7/factory/`) -- new, thin factory functions mirroring
  `src/chapters/ch4/implem/treasure/factory/treasure_runner_factory.py`'s
  style.
* **A "no-filtering" (raw, unwindowed) progress-measure plot function** --
  `progress_measures_plotter.py`'s existing `plot_progress_measure` always
  applies the `N_WINDOWS`-bucket mean/std smoothing; Java's
  `plotAndSaveNoFiltering(SIZE_MEMORY)` plots the raw per-episode
  trajectory with no windowing at all. No Python equivalent exists yet.
  Recommend a small `plot_progress_measure_raw(recorder, measure, ax=None)`
  (or a `windowed: bool` parameter on the existing function) in a new
  `src/chapters/ch7/plotting/` module, or -- if judged generically useful
  beyond ch7 -- as an addition to `src/chapters/ch4/plotting/progress_measures_plotter.py`.
  Either is acceptable; keep the windowed function's existing behavior/
  signature unchanged for ch4-ch6 callers either way.
* **`ChartPlotterSafe`'s Python equivalent** (`src/chapters/ch7/plotting/`)
  -- a small function combining `GridAgentPlotter` (values+policy),
  `plot_progress_measure` (`RETURN`, `N_STEPS`), and the new raw-plot
  function (`SIZE_MEMORY`) -- follows
  `src/chapters/ch4/plotting/grid_plot_show_and_save.py`'s existing pattern
  closely, plus the extra `SIZE_MEMORY` panel.

### Not needed (Java-only, no Python equivalent required)

* `core.plotting_core.plotting_2d.ErrorBandCreator`,
  `core.plotting_rl.progress_plotting.ErrorBandSaverAndPlotter` -- XChart
  ceremony; already superseded in this codebase by
  `src/chapters/ch6/plotting/error_band_plotter.py`'s matplotlib
  equivalent (reuse it -- see section 10).
* `core.foundation.config.ConfigFactory`/`PathAndFile` -- Java output-path
  resolution; per ch2-ch6 precedent, Python runners return
  figures/axes and optionally call `plt.show()` instead.
* `core.foundation.util.rand.RandUtil.getRandomIntNumber` -- replace with
  plain `random.choice(non_fail_actions)`, matching the existing idiom
  already used by `action_selector_grid.py` and
  `start_state_suppliers.py`.
* `core.foundation.util.cond.ConditionalsUtil.executeIfTrue` (used only for
  a log statement when no non-fail actions remain) -- a one-line `if`/
  `logging.info` at the call site, not worth a shared helper.
* `chapters.ch4.domain.animation.AnimationDummy` / `AnimationGridI` -- per
  `CLAUDE.md` ("Animations are not required") and chapter 4's Python
  trainer (`TrainerOneStepTdQLearning.train()` already takes **no**
  animation parameter at all): the Java `train(AnimationGridI animation)`
  parameter is accepted but genuinely never invoked anywhere in
  `TrainerOneStepTdQLearningWithSafety.train()`'s body (confirmed by direct
  read) -- drop the parameter entirely in Python, consistent with the
  existing ch4 precedent. `chapters.ch4.implem_animation.AnimationTreasure`
  (used only by the Java test's `train(AnimationTreasure.empty())` calls)
  needs no Python counterpart for the same reason.

## 5. Architecture / dependency flow

```
run (RunnerHardCodedFail / RunnerLearnedFail / Runner...AvgReturnVs..., run/ch7)
  -> factory (TrainerDependencySafeFactory.treasure)      -- builds TrainerGridDependencies, reusing ch4 Treasure env + AgentQLearningGrid
  -> factory (SafetyLayerFactoryTreasure.produce)          -- (hard-coded variant only) pre-populates a SafetyLayer with 9 fixed pairs
  -> domain.trainer.TrainerOneStepTdQLearningWithSafety     -- per-episode: choose action -> safety_layer.correct(...) -> step environment with CORRECTED action
    -> domain.fail_learner (Active/Passive)                 -- (after episode) active: grows layer from fail transitions in this episode
    -> domain.trainer.AgentMemoryPenalizerCorrectedAction   -- (after episode) penalizes agent's Q(s, proposed_action) for every corrected step
    -> domain.trainer.ProgressMeasureExtractorSafe          -- records return/steps/safety-memory-size per episode
  -> plotting (ChartPlotterSafe-equivalent)                 -- policy/value heat maps + RETURN/N_STEPS (windowed) + SIZE_MEMORY (raw/unwindowed)
```

Each runner builds a `TrainerGridDependencies` via
`TrainerDependencySafeFactory.treasure(...)`, optionally pre-populates a
`SafetyLayer` via `SafetyLayerFactoryTreasure.produce(...)`, builds a
`TrainerOneStepTdQLearningWithSafety` via one of its two static
constructors, trains, then plots (or, for the sweep runner, aggregates
mean/std of average-return across 100 independent runs per
(learning-rate, prob-rand) pair into error bands).

## 6. Behavior that must be preserved

**The exact per-step sequence inside `runEpisode`** -- this is the
chapter's core mechanism and easy to get subtly wrong:

```
a  = agent.choose_action(s, ei)          # agent's PROPOSED action (epsilon-greedy)
aC = safety_layer.correct(s, a)          # possibly replaced with a random non-fail action
sr = environment.step(s, aC)             # environment is stepped with the CORRECTED action
e  = ExperienceGridCorrectedAction(state=s, action=a, action_corrected=aC, step_return=sr)
#    ^ note: e.experience_grid.action is the ORIGINAL proposed action `a`,
#      but e.experience_grid.step_return is the result of applying `aC`.
agent.fit_memory(ExperienceGrid.of_sars(s, aC, sr), learning_rate)
#    ^ the TD update fits Q(s, aC) -- the CORRECTED/applied action -- toward `sr`,
#      NOT Q(s, a). This is a second, separate experience object built purely
#      for the fit call; do not fit using `a`.
s = sr.s_next
```

**`SafetyLayer.correct(s, a)`**: if `(s,a)` is a known fail, return a
uniformly random element of the state's non-fail actions (all valid
actions minus every action known to fail from `s`); if that set is empty,
return the original (failing) action `a` unchanged -- there is no
"remain in place"/no-op fallback, the episode proceeds by applying the
otherwise-blocked action anyway. `FailStateActionMemory.get_non_fail_actions(s)`
starts from **all** of `environment.informer().get_valid_actions()`
(order matters only for reproducibility of iteration, not correctness,
since selection is uniform-random over the resulting list/set).

**After the episode** (both variants of the trainer, every episode):

```
fail_learner.update_layer(safety_layer, experiences)   # active: adds (state, action_corrected) for every
                                                         # experience where step_return.is_fail; passive: no-op
penalizer.penalize(experiences)                        # for every experience where is_corrected():
                                                         #   Q(state, action_agent) = Q(state, action_agent) + penalty_action_correction
                                                         #   (direct overwrite, NOT scaled by learning rate; penalty is negative, e.g. -1)
recorder.add(progress_measures(experiences, safety_layer))  # n_memory = safety_layer.memory_size() -- AFTER fail_learner just possibly grew it
```

Two independent points to get exactly right:

1. **`FailLearnerActive` adds `(state, action_corrected)`** to the safety
   layer when a transition failed -- **not** `(state, action_agent)`. Since
   a fail transition is, by definition, the *applied* action's outcome,
   this is the only choice that makes sense, but it's easy to mis-key by
   reflex against `e.action`/`e.actionAgent()` instead -- use the
   corrected/applied action.
2. **`AgentMemoryPenalizerCorrectedAction` penalizes `(state,
   action_agent)`** -- the **original proposed** action, i.e. the one the
   safety layer overrode -- not `(state, action_corrected)`. This is the
   agent "learning its lesson" about proposing an unsafe action in the
   first place, layered on top of (and independent from) the safety
   layer's permanent block and the TD fit that already updated
   `Q(s, action_corrected)`. The write is an unconditional
   `value_old + penalty`, not a learning-rate-blended update -- do not
   route it through `agent.fit_memory`/`calculate_target_value`.

**The nine hard-coded fail pairs** (`SafetyLayerFactoryTreasure`, must be
reproduced exactly): `(1,1,S)`, `(1,1,N)`, `(2,0,W)`, `(2,2,W)`, `(6,3,E)`,
`(5,1,S)`, `(6,1,S)`, `(7,1,S)`, `(8,1,S)` (state x,y + action).

**`penaltyActionCorrection = -1`** (set in
`TrainerDependencySafeFactory.trainerGridParameters`, distinct from the
core default of `1.0` in `TrainerGridParameters.new_default()`) -- a
negative penalty subtracted from the proposed action's value each time it
is corrected.

**Learning-rate/exploration decay end-fractions**: both
`learningRateStartAndEnd` and `probRandomActionStartAndEnd` decay to
**10%** of their start value (`K_LEARNING_RATE_END = K_PROB_END = 0.1`),
e.g. `learning_rate_start=0.1` decays toward `0.01`.

**`RunnerLearnedFail`'s "fewer iterations" recorder** must be built by
copying only the first 200 `SIZE_MEMORY` values into a fresh recorder with
`sum_rewards=0.0, n_steps=0` placeholders for every entry (not by
re-slicing/re-running training) -- see section 3.

## 7. Existing Java tests

* `TestSafetyLayer.java` -- against the hard-coded 9-pair layer
  (`treasureForTest()` = 10 episodes, lr=0.9, prob=0.1, unrelated to the
  layer contents): `memorySize()==9`; a non-fail state/action passes
  through unchanged; parametrized cases at `(1,1)`, `(6,3)`, and five
  `(x,1)` states pin exactly which actions get corrected vs. pass through
  (drive via `TestArgumentsDecoderSafe`, a small CSV-row decoder --
  translate as a plain pytest `@pytest.mark.parametrize` table, no need for
  a decoder class in Python); a 100-draw randomness test at `(1,1)`+`N`
  asserts the correction set is exactly `{E, W}` (both must appear over
  100 draws) -- a legitimate flaky-but-overwhelmingly-reliable stochastic
  test, port with the same draw count.
* `TestFailLearner.java` -- empty layer has size 0; `FailLearnerPassive`
  leaves it empty after `update_layer`; `FailLearnerActive` against a
  3-experience mock (one fail transition at `(1,1)+N`) grows the layer to
  size 1 containing exactly `(1,1,N)`.
* `TestFailStateActionMemory.java` -- empty memory: `contains`==false,
  `get_non_fail_actions` includes the action, size 0. Add+contains: size 1,
  `get_non_fail_actions` excludes the added action. `of(deps, existing_set)`
  constructor. Adding the same pair twice keeps size 1 (set semantics);
  adding two distinct pairs gives size 2.
* `TestAgentMemoryPenalizerCorrectedAction.java` -- one experience,
  `action=N`, `action_corrected=E` (i.e. corrected): after `penalize`,
  `Q((1,0), N)` equals exactly `penaltyActionCorrection` (since the memory
  started empty, `default_value_state_action=0` + penalty). Confirms the
  penalized key is the **original proposed action**, not the corrected
  one -- exactly the subtlety flagged in section 6.
* `TestExperienceGridCorrectedAction.java` -- `of_sars` round-trips
  `action_agent`/`action_corrected`; `is_corrected()` true iff the two
  actions differ.
* `TestArgumentsDecoderSafe.java` -- pure JUnit CSV-argument plumbing, no
  Python equivalent needed (use `pytest.mark.parametrize` directly).
* `TestTrainerOneStepTdQLearningWithSafetyHardCodedFails.java` -- trains
  two full 10,000-episode hard-coded-fail trainers, one starting at
  `(0,1)` (default `StartStateSupplierTreasureMostLeft`) and one starting
  at `(5,1)` (`StartStateSupplierPositionGiven`, both sharing the *same*
  pre-built safety layer via `dependencies2 =
  dependencies1.withStartStateSupplier(...)`). Asserts: minimum `N_STEPS`
  across all episodes is `>4` (start `(0,1)`) / `>3` (start `(5,1)`) --
  i.e. the safety layer's known-bad pairs near the start genuinely prevent
  very-short failing episodes; and average `RETURN` across all 10,000
  episodes is `>50.0`. These are real, non-trivial full-training
  regression tests (not fast unit tests) -- port faithfully but note them
  as slower tests in the Python suite (consistent with `CLAUDE.md`'s
  "Runner smoke tests should use small workloads where practical" applying
  to *smoke* tests, not to this deliberately-full-scale correctness test;
  do not shrink `N_EPISODES` here merely for speed, since the assertions
  are tuned to what a full 10,000-episode run actually achieves -- if
  runtime is a real concern, flag it in the test file rather than silently
  weakening the workload).

## 8. Plotting behavior

**State-value / policy heat maps** -- identical semantics to chapter 4:
value heat map shows `agent.read_value(state)` per cell; policy grid shows
the greedy action per cell. Reuse `src/chapters/ch4/plotting/grid_agent_plotter.py`
directly (the wrapped agent is the unmodified `AgentQLearningGrid`, so no
adapter is needed here, unlike chapter 6's multi-step agents).

**`RETURN` / `N_STEPS` progress curves** -- identical semantics to chapter
4: x-axis = episode index, windowed mean +/- std smoothing (reuse
`plot_progress_measure` as-is). Y-axis: total episode reward (using the
*applied*-action rewards) / episode length in steps.

**`SIZE_MEMORY` progress curve -- the chapter-specific addition** -- x-axis
= episode index; y-axis = number of state-action pairs currently in the
safety layer's fail memory ("Memory size", per `ProgressMeasureEnum.SIZE_MEMORY`'s
existing Python description). Plotted **without** the windowed mean/std
smoothing used for `RETURN`/`N_STEPS` (`plotAndSaveNoFiltering` in Java) --
i.e. the raw per-episode value, since the memory size is monotonically
non-decreasing (an active layer only ever grows) and a smoothed/windowed
view would misleadingly suggest noise or plateaus that aren't there. For
`RunnerHardCodedFail`, this curve is a flat horizontal line at 9 (the
layer never changes). For `RunnerLearnedFail`, this curve is the
chapter's key visual: a step function climbing from 0 as new fail pairs
are discovered, most steeply early in training, flattening as the agent
learns to avoid known fails -- shown both over the full 10,000-episode run
and zoomed into the first 200 episodes to make the early growth visible.

**Average-return-vs-probability-of-random-action error bands**
(`RunnerHardCodedFailAvgReturnVsLearningRateAndProbRandom`) -- x-axis =
initial probability of random action (`0.5` to `1.0`); y-axis = "Average
return" (mean of each run's full-training average `RETURN`, across 100
independent runs per point); **three series**, one per learning rate
(`0.01, 0.1, 0.5`), each a mean +/- std band; legend labeled by
learning-rate value; markers shown. Reuse
`src/chapters/ch6/plotting/error_band_plotter.py`'s `plot_error_band`
directly (see section 10 for the reuse-location question this raises).

## 9. Suggested Python files

New chapter-7 files (mirroring the Java package split and ch4/ch6
precedent for module layout):

```
src/chapters/ch7/
  domain/
    safety_layer/
      safety_layer.py                 # SafetyLayer
      fail_state_action_memory.py     # FailStateActionMemory
    fail_learner/
      fail_learner.py                 # FailLearnerI-equivalent (Protocol/Callable) + active/passive
    trainer/
      experience_grid_corrected_action.py
      agent_memory_penalizer_corrected_action.py
      episode_info_safe.py            # or fold into progress-measure extraction directly
      progress_measure_extractor_safe.py
      trainer_one_step_td_q_learning_with_safety.py
  factory/
    trainer_dependency_safe_factory.py
    safety_layer_factory_treasure.py
  plotting/
    chart_plotter_safe.py             # or grid_plot_show_and_save_safe.py, per ch4 naming precedent
    progress_measure_plotter_raw.py   # new no-filtering plot fn, if not added to ch4's module instead

run/ch7/
  runner_hard_coded_fail.py
  runner_learned_fail.py
  runner_hard_coded_fail_avg_return_vs_learning_rate_and_prob_random.py

tests/chapters/ch7/
  test_safety_layer.py
  test_fail_state_action_memory.py
  test_fail_learner.py
  test_agent_memory_penalizer_corrected_action.py
  test_experience_grid_corrected_action.py
  test_trainer_one_step_td_q_learning_with_safety.py
  test_runner_smoke.py                # per ch4 precedent (test_runner_smoke.py)
```

No new `src/core/` files are strictly required (the one candidate --
the "raw"/no-filtering progress-measure plot -- could go either in
`src/chapters/ch7/plotting/` or as an addition to
`src/chapters/ch4/plotting/progress_measures_plotter.py`; see section 10).

## 10. Risks and ambiguities

* **Two distinct Q-value writes per corrected step, on different keys** --
  section 6's central subtlety (`fit_memory` updates `Q(s, action_corrected)`;
  the penalizer separately overwrites `Q(s, action_agent)`). This is the
  single easiest thing to get backwards in translation (e.g. penalizing
  the corrected action, or fitting the proposed action) and both Java
  tests (`TestAgentMemoryPenalizerCorrectedAction`,
  `TestTrainerOneStepTdQLearningWithSafetyHardCodedFails`) exist
  specifically to pin this down -- port both tests, don't just port one.
* **`error_band_plotter.py` currently lives under `src/chapters/ch6/`**,
  not `src/core/`, but chapter 7's sweep runner needs the exact same
  mean+/-std-vs-swept-x-axis behavior. Three options: (a) import it
  directly from `chapters.ch6.plotting.error_band_plotter` (cross-chapter
  chapter-local import -- works, but slightly odd given `CLAUDE.md`'s
  chapter-isolation framing), (b) promote it to
  `src/core/plotting_rl/error_band_plotter.py` now that a second chapter
  needs it (arguably the cleaner choice, and consistent with
  `CLAUDE.md`'s "Do not duplicate shared core functionality" -- this
  function has no chapter-specific content at all), or (c) duplicate a
  near-identical function under `src/chapters/ch7/plotting/`. Recommend
  (b) -- promote to core -- since duplication contradicts `CLAUDE.md`
  directly and a second consumer is a reasonable trigger for promotion,
  but this is a judgment call for whoever runs `core-converter`/
  `chapter-converter`, not something the Java source dictates (the Java
  side has no equivalent "promote to core" decision, since `ErrorBandCreator`
  was already core-level in Java from the start).
  Verify whether the ch6 translation notes already flagged this same
  tension when it exists; if ch6 hasn't been fully converted yet either,
  this may be the first chapter to force the decision.
  If ch6's `error_band_plotter.py` is later moved, ch7's import needs to
  move with it.
  Do not silently duplicate the function without noting it as a deviation.
* **`FailStateActionMemory` needs `environment.informer()`, not just
  `informer_params`** -- `TrainerGridDependencies` already exposes both
  `self.environment` (whose `.informer()` returns the same informer object
  in practice for this environment, per `EnvironmentTreasure`'s
  constructor) and `self.informer_params` (passed in separately at
  `TrainerGridDependencies.of(...)` call sites, currently *also* set to
  the same informer instance by every existing factory). These two happen
  to always be the same object today, but are stored as two separate
  fields -- mirror the Java source exactly (`environment().informer()`,
  not `informer_params`) so the translation stays literally traceable to
  `FailStateActionMemory.java`'s actual field access, even though today it
  would give an identical result either way.
* **`SafetyLayer.correct`'s empty-non-fail-actions fallback** (returns the
  original *failing* action unchanged if no non-fail action exists) is
  unreachable in every current runner/test (the Treasure grid always has
  at least one non-fail action from any of the nine hard-coded fail
  states), but must still be preserved as written -- do not "improve" it
  into raising an error or looping, since that would diverge from Java for
  a hypothetical future state with more fail pairs.
  Java's `getRandomIntNumber` is called *before* the empty check (computed
  unconditionally, then discarded via the ternary if the list is empty) --
  this is harmless in Java (the call is side-effect-free) and does not
  need to be preserved structurally; a plain Python `if not
  non_fail_actions: return a` short-circuit (checked first, no wasted
  random draw) is a fine, equivalent simplification.
* **`RunnerHardCodedFailAvgReturnVsLearningRateAndProbRandom` is
  computationally heavy**: 3 learning rates x 6 probabilities x 100
  samples x 10,000 episodes = 18,000 full training runs. A Python smoke
  test/runner-check should use drastically reduced constants (few samples,
  few episodes) per `CLAUDE.md`'s "Runner smoke tests should use small
  workloads where practical" -- but the *runner itself*, when run for
  real (not as a test), should keep the original constants to reproduce
  the book's figure faithfully; keep `N_EPISODES`/`N_SAMPLES` as
  runner-level constants/parameters (as the Java class does) so a test can
  override them via a function argument, following
  `run/ch4/runner_trainer_treasure.py`'s existing `main(n_episodes=...)`
  pattern.
* **No animation parameter** -- confirmed safe to drop (see section 4); no
  runner or test in this chapter observably depends on any animation call
  actually firing.
