# Chapter 6 Analysis (Java -> Python)

Analysis only. No Python or Java files were created or modified.

## 1. Chapter purpose

Chapter 6 introduces **multi-step Sarsa** (n-step TD control), replacing the
one-step TD target used in chapter 4 with an n-step (`backupHorizon`)
discounted return, optionally bootstrapped with the state-action value
`backupHorizon` steps ahead. It builds a generic, environment-agnostic
multi-step training framework (`chapters.ch6.domain`) with **no new grid
mechanics of its own** — it reuses chapter 3's splitting-path grid and
chapter 4's Treasure grid unchanged (`chapters.ch6.domain.environment` is
literally an empty placeholder package with a `read_me` file stating this).

Three algorithmic variants are demonstrated, all built on the same
`TrainerDependenciesMultiStep` bundle and `ReturnCalculator`:

* **State-action control, "after episode"** (`TrainerStateActionControlAfterEpisode`):
  generate a whole episode first, then apply first-visit n-step-Sarsa updates
  for every step using the pre-computed multi-step results.
* **State-action control, "during episode"** (`TrainerStateActionControlDuringEpisode`):
  step the environment online; as soon as `tau = t - backupHorizon + 1 >= 0`,
  immediately apply the update for `tau` (memory updates lag `backupHorizon`
  steps behind the current step), plus a final flush of any still-pending
  `tau` values after the episode ends.
* **State prediction** (`TrainerStatePredictor`): not control — fits
  state-*action* values toward the n-step return under a **fixed** exploring
  policy (`PROB_RANDOM = 0.1` constant inside the trainer, unrelated to the
  dependencies' own decaying exploration schedule), used to show that a
  larger `backupHorizon` reduces bias/variance of a state-value estimate.

Applied to two reused environments: the **splitting path** (chapter 3) and
**Treasure** (chapter 4). A fifth runner (`RunnerPlotErrorState10Versus...`)
performs a hyperparameter sweep over `backupHorizon` x learning rate,
plotting mean/std return as error bands.

RL concepts demonstrated: n-step returns (`G_t^{(n)}`), the
after-episode vs. during-episode (online) update-timing tradeoff for
otherwise-identical n-step Sarsa, first-visit update gating, bias/variance
reduction of a state-value estimate as backup horizon grows, and a
hyperparameter sweep visualized as mean +/- std error bands.

## 2. Relevant Java files

### CHAPTER — domain (generic multi-step framework, algorithm-agnostic)

`chapters.ch6.domain`:

* `agent/AgentGridMultiStepI.java` — the interface every ch6 agent
  implements: `getMemory()`, `chooseAction(s, probRandom)`,
  `chooseActionNoExploration(s)`, `fit(MultiStepResultGrid, learningRate)`,
  `calculateValueTarget(MultiStepResultGrid) -> double`, three `read(...)`
  overloads (`StateActionGrid`, `StateGrid`, `StateGrid+ActionGrid`).
  Mirrors chapter 4's `AgentGridI` (`core.gridrl`) but adds
  `calculateValueTarget`.
* `animation/AnimationGridMultiStepI.java`, `AnimationGridMsEmpty.java` —
  animation hook interface + no-op default (`isEmpty`, `start()`,
  `postStep(state, ei, eiMax, pRand, reward)`, `postEpisode(agent, env, ei)`).
  Only `TrainerStatePredictor.train(animation)` actually calls these; the
  no-op default is used by `TrainerStatePredictor.train()` (no-arg overload)
  and by both control trainers implicitly (they never take an animation
  parameter at all).
* `trainer_dep/core/TrainerDependenciesMultiStep.java` — the dependency
  bundle (`@With` record): `agent` (`AgentGridMultiStepI`), `environment`
  (`core.gridrl.EnvironmentGridI`), `trainerParameters`
  (`TrainerParametersMultiStepGrid`), `startStateSupplier`
  (`core.gridrl.StartStateGridSupplierI`), `decLearningRate` /
  `decProbRandomAction` (both `core.foundation.gadget.math.LogarithmicDecay`,
  built from the trainer parameters' start/end pairs and `nEpisodes`),
  `stepCounter` (`Counter.ofMaxCount(nStepsMax)`). Helper methods:
  `getStartState()`, `backupHorizon()`, `getStepCounter()` (returns a
  **fresh** `Counter` each call, not the stored `stepCounter` field —
  see risk section), `calcLearningRatet(i)`, `calcProbRandomActiont(i)`,
  `fitAgent(msr, learningRate)`.
* `trainer_dep/core/TrainerI.java` — marker interface: `train()`,
  `getDependencies()`.
* `trainer_dep/core/ReturnCalculator.java` — computes the n-step return
  `G` at time `tau` given the full experience list (see section 6 for the
  exact formula). Internally builds a `CommonParams` record per call
  (`backupHorizon`, `gamma`, `stepFutureExp = tau + backupHorizon`,
  `nStepsEpis`, an `EpisodeInfo`, `tau`).
* `trainer_dep/episode_generator/EpisodeGeneratorGrid.java` — runs one full
  Sarsa episode: choose `action` for the start state, loop
  `step -> chooseAction(next) -> record ExperienceGrid.ofSarsa(...) ->
  advance`, until `isTerminal` or a **fresh** `Counter.ofMaxCount(nStepsMax)`
  is exceeded (not the dependencies' shared `stepCounter` — a locally
  constructed one). Returns `List<ExperienceGrid>`.
* `trainer_dep/episode_generator/EpisodeInfo.java` — a read-only view over
  an experience list: `endExperience()`, `rewards()`, `sumRewards()`,
  `nSteps()`, `experienceAtTime(t)`, `rewardAtTime(t)`, `stateNewAtTime(t)`,
  `actionNewAtTime(t)` (`Optional`), `isFirstVisit(sa, listPosition)`
  (earliest matching `(state,action)` index in the whole list, compare to
  `listPosition`), `getRewards(time, idxEnd)` (rewards in
  `[time, min(idxEnd-1, nExperiences-1)]`), `getStateFutureOptional(idxEnd)`
  / `getActionFutureOptional(idxEnd)` (empty if `idxEnd > nExperiences-1`,
  else `stateNewAtTime(idxEnd-1)` / `actionNewAtTime(idxEnd-1)`),
  `isIndexOutSide(idxEnd)`.
* `trainer_dep/param/TrainerParametersMultiStepGrid.java` — `@Builder @With`
  record: `nStepsMax`, `nEpisodes`, `gamma`,
  `learningRateStartAndEnd: Pair<Double,Double>`,
  `probRandomActionStartAndEnd: Pair<Double,Double>`, `backupHorizon`.
* `trainer_dep/result_generator/MultiStepResultGrid.java` — `@Builder`
  record: `state`, `action`, `sumRewards` (discounted sum of rewards over
  the horizon), `stateFuture: Optional<StateGrid>`,
  `actionFuture: Optional<ActionGrid>`; `isStateFuturePresent()`.
* `trainer_dep/result_generator/MultiStepResultsGrid.java` — a thin
  `List<MultiStepResultGrid>` wrapper: `create(nSteps)`, `size()`, `add`,
  `resultAtStep(i)`, `toString()`.
* `trainer_dep/result_generator/MultiStepResultsGeneratorGrid.java` —
  converts a raw `List<ExperienceGrid>` into a `MultiStepResultsGrid`: for
  each `time`, `idxEnd = time + backupHorizon`, `rewards =
  info.getRewards(time, idxEnd)`, `sumRewards =
  MyRewardListUtils.discountedSum(rewards, gamma)` (**note**: this is a
  discounted sum indexed from 0 within the window, i.e.
  `sum_k gamma^k * reward[time+k]` for `k=0..len-1` — *not* pre-multiplied by
  `gamma^tau`; the `ReturnCalculator`'s equivalent computation for the
  "during episode" path uses `gamma^(k-tau)` which is the same thing
  algebraically), `stateFuture`/`actionFuture` from
  `getStateFutureOptional`/`getActionFutureOptional`. Used by the
  after-episode trainer and the state predictor (both precompute all
  per-step results up front); **not** used by the during-episode trainer,
  which instead calls `ReturnCalculator` directly per `tau` as steps arrive.
* `trainers/after_episode/TrainerStateActionControlAfterEpisode.java` — per
  episode: generate full experience list -> generate `MultiStepResultsGrid`
  -> for each step `j`, if `EpisodeInfo.isFirstVisit(StateActionGrid(state,
  action), j)`, `dependencies.fitAgent(msResults.resultAtStep(j),
  learningRate)`. Records one `ProgressMeasures` per episode via
  `ProgressMeasureExtractorMultiStep` (uses the whole episode + msResults).
* `trainers/during_episode/TrainerStateActionControlDuringEpisode.java` — per
  episode: `ExperienceListCreator.createExperiences(i)` (steps the
  environment, applying online updates internally as steps accumulate) ->
  after the loop, `updateAgentMemory(...)`: for
  `tau` in `[max(0, nExperiences - backupHorizon), nExperiences-1]`, apply
  `memoryUpdater.updateAgentMemory(tau, experiences, learningRate)` — this
  is the **final flush** of any `tau` positions near the episode end that
  weren't already covered by the online updates during `createExperiences`
  (see next item). Records one `ProgressMeasures` per episode via
  `ProgressMeasuresExtractorDuring` (recomputes a fresh TD-style error per
  step using `ReturnCalculator`, independent of the actual updates applied).
* `trainers/during_episode/ExperienceListCreator.java` — the online step
  loop: `sa = (startState, chooseAction(startState))`; loop: `step(sa)`,
  choose `actionNext` for the resulting state, append
  `ExperienceGrid.ofSarsa(...)`, `tau = stepCounter.getCount() -
  backupHorizon`; **if `tau >= 0`, immediately call
  `memoryUpdater.updateAgentMemory(tau, experiences, learningRate)`** (this
  is the defining "during episode" behavior: updates fire as soon as enough
  steps exist, `backupHorizon` steps behind the current step, *while the
  episode is still running*); advance `sa`; increment
  `dependencies.stepCounter()` (**the dependencies' shared, stored
  `Counter`**, reset via `dependencies.stepCounter().reset()` at the top of
  `createExperiences` — unlike `EpisodeGeneratorGrid`, which uses a locally
  constructed counter). Loop terminates on `isTerminal` or the shared
  counter exceeding `nStepsMax`.
* `trainers/during_episode/MultiStepMemoryUpdater.java` — `updateAgentMemory
  (tau, experiences, learningRate)`: `sumOfRewards =
  returnCalculator.calculateReturnAtTau(tau, experiences)`; reads the old
  `Q(s,a)` at `experiences[tau]`'s `(state,action)`, computes `valueTar =
  saValue + learningRate * (sumOfRewards - saValue)`, and **writes directly
  to `agent.getMemory().write(...)`** rather than calling `agent.fit(...)`
  — i.e. this bypasses the agent's own `fit`/`calculateValueTarget`
  abstraction and always does a plain state-action-value update (see risk
  section — this means `AgentGridMultiStepBestActionSplitting`'s
  fixed/dummy-action indirection in `fit` is **not** exercised by the
  during-episode trainer, only by the after-episode trainer and state
  predictor, both of which call `agent.fit(msr, learningRate)` directly).
* `trainers/state_predictor/TrainerStatePredictor.java` — per episode:
  generate full episode at fixed `PROB_RANDOM = 0.1` (a **local constant**,
  not the dependencies' decaying `probRandomAction` schedule) -> generate
  `MultiStepResultsGrid` -> for each step, `agent.fit(msr, learningRate)`
  (learning rate **is** taken from a fresh
  `LogarithmicDecay.of(lrStart, lrEnd, nEpisodes)` built inline from
  `dependencies.trainerParameters().learningRateStartAndEnd()` — a
  duplicate/independent decay schedule from the one stored in
  `dependencies.decLearningRate`, though numerically identical since built
  from the same parameters) -> posts to the (possibly no-op) animation
  after each step and each episode.

### CHAPTER — implem (`splitting`, `treasure`) and factory

`chapters.ch6.implem`:

* `splitting/agent/AgentGridMultiStepBestActionSplitting.java` — a
  fixed rule-based policy (not learning): `chooseAction` returns `N` at
  `(2,1)`, else `E`; `fit`/`read` route through a **dummy fixed action**
  (`DUMMY_ACTION = E`) regardless of the actual action passed, effectively
  making this a **state**-value memory dressed as a state-action memory
  (every write/read uses `(state, E)` as the key, so `calculateValueTarget`
  and `read(s)` are consistent but `read(s,a)` for `a != E` is meaningless).
  Backed by `core.gridrl.StateActionMemoryGrid` + chapter 3's
  `InformerSplitting`. `calculateValueTarget(ms)`: `sumRewards + (stateFuture
  present ? read(stateFuture) : 0)` — a plain n-step state-value target
  (see section 6 for the shared math, this is the "given policy" / value
  **prediction** shape, since this agent never learns its policy).
* `splitting/agent/AgentGridMultiStepRandomActionSplitting.java` — subclass
  of the above; overrides only `chooseAction` to randomize N/S at the split
  cell `(2,1)` (uniform via `RandUtil.randomNumberBetweenZeroAndOne() < 0.5`),
  else `E`. Same dummy-action memory as the parent.
* `splitting/agent/AgentGridMultiStepLearnerPolicySplitting.java` — a real
  learning agent: `core.gridrl.ActionSelectorGrid` for epsilon-greedy action
  choice, `StateActionMemoryGrid` for state-action values. `fit`:
  `memory.fit(StateActionGrid(state,action), calculateValueTarget(ms),
  learningRate)`. `calculateValueTarget(ms)`: `sumRewards + (stateFuture
  present ? memory.read(stateFuture, actionFuture) : 0)` — a genuine n-step
  **Sarsa** target (bootstraps off `Q(s', a')`, not `max_a' Q(s',a')`).
  `read(s)` (no action) returns the value of the **greedy** action
  (`chooseActionNoExploration(s)` then read that state-action pair).
* `splitting/agent/StartStateGridSupplierMostLeftSplitting.java` — fixed
  start state `(0,1)`, `environmentName() = EnvironmentSplittingPath.NAME`.
* `treasure/agent/AgentGridMultiStepTreasure.java` — structurally identical
  to `AgentGridMultiStepLearnerPolicySplitting` (same epsilon-greedy
  selector + Sarsa n-step target), built from chapter 4's
  `EnvironmentParametersTreasure` / `InformerTreasure` instead.
* `factory/AgentGridMultiStepFactory.java` — builds each of the four agents
  with their `AgentGridParameters`:
  * splitting best/random-action agents: `discountFactor=1.0, tdMax=10`.
  * splitting learner agent (`learnBestActionSplitting`):
    `discountFactor=1.0, tdMax=10`, built from a caller-supplied
    `EnvironmentParametersSplitting` (so it can reflect the "learn" grid
    parameters' overridden reward/actions — see next item).
  * treasure agent (`createTreasure`): `defaultValueStateAction=0,
    discountFactor=1.0, tdMax=100.0`.
* `factory/TrainerDependenciesFactorySplitting.java` — four factory methods,
  all building `TrainerDependenciesMultiStep` around chapter 3's
  `EnvironmentSplittingPath`:
  * `givenOptimalPolicySplitting(backupHorizon, nEpisodes, learningRateStart)`
    — best-action (fixed-policy) agent, **default** grid parameters
    (`EnvironmentParametersSplittingFactory.produce()`, unmodified).
  * `givenRandomPolicySplitting(...)` — random-at-split agent, same default
    grid parameters.
  * `learnPolicySplittingAfterEpis(...)` — learner agent, grid parameters
    **overridden**: `validActions = [N, S, E]` (**identical set** to the
    default `[N, E, S]` from `EnvironmentParametersSplittingFactory.produce()`
    — only the list order differs, which may affect tie-breaking order in
    `ActionSelectorGrid`'s "first matching best action in `validActions`
    order" logic, but does not change the *set* of legal actions — worth a
    one-line note, not a behavior bug) and `rewardMove = REWARD_MOVE_SMALL_PEN
    (-1e-2)` (default is `0.0` — this is a real, deliberate behavioral change:
    a small per-step penalty to encourage shorter paths, present **only** in
    the "learn" variants, not in `givenOptimalPolicySplitting`/
    `givenRandomPolicySplitting`). Trainer parameters:
    `nStepsMax=100, gamma=1, learningRateStartAndEnd=(lrStart,
    lrStart*0.1), probRandomActionStartAndEnd=(0.9, 0.01)`.
  * `learnPolicySplittingDuringEpis(...)` — calls
    `learnPolicySplittingAfterEpis` then **overrides**
    `probRandomActionStartAndEnd` to `(0.9, 0.01)` again (a no-op, since it's
    already that value from the base call — likely leftover/defensive code,
    not a bug) and re-derives a fresh `EnvironmentSplittingPath` from the
    same overridden grid parameters (functionally identical environment
    instance, just rebuilt).
* `factory/TrainerDependenciesFactoryTreasure.java` — `treasure(backupHorizon,
  nEpisodes, learningRateStart)`: builds the treasure agent, chapter 4's
  `EnvironmentTreasure` with `rewardAtFailPos` **overridden to `0.0`**
  (Java comment: "no penalty for sarsa (on-policy learning)" — i.e. the
  default Treasure fail penalty, presumably negative in chapter 4's default
  parameters, is explicitly zeroed out here) and `rewardMove` overridden to
  `-1e-2` (same small per-step penalty as splitting). Trainer parameters:
  `nStepsMax=100, gamma=1, probRandomActionStartAndEnd=(0.9, 0.1),
  learningRateStartAndEnd=(lrStart, lrStart*0.1)`. Uses chapter 4's
  `StartStateSupplierTreasureMostLeft`.

### CHAPTER — animation (out of scope, no prior-chapter precedent)

* `implem_animation/AnimationSplit.java` — Swing-based live animation
  (agent position + value heat map) tied specifically to
  `EnvironmentSplittingPath` (casts its `EnvironmentGridI` argument). Per
  `CLAUDE.md` ("Animations are not required") and the absence of *any*
  animation translation in chapters 2-5's existing Python code (verified —
  no `animation` module anywhere under `src/chapters` or `src/core`), this
  should **not** be translated. Only its non-animation dependency —
  `AnimationGridMsEmpty`/`AnimationGridMultiStepI` as a no-op default
  parameter to `TrainerStatePredictor.train(...)` — needs a Python
  equivalent, and only if the Python `TrainerStatePredictor` chooses to keep
  the pluggable-animation-hook shape at all (a Python translation may
  instead simply give `train()` no animation parameter, since nothing else
  in the chapter calls it with a real animation — see section 9).

### CHAPTER — plotting

`chapters.ch6.plotting`:

* `GridAgentPlotterMultiStep.java` — extends chapter 4's shared
  `core.plotting_rl.chart.GridAgentPlotter`, overriding
  `getValueInStateAsString` (reads via the multi-step agent's `read(state)`)
  and `getActionAsString` (`agent.chooseActionNoExploration(state)`). Pure
  adapter over the same grid/heat-map plotting code already used by
  chapters 3-5's Python translations (`src/chapters/ch4/plotting/
  grid_agent_plotter.py`).
* `ProgressMeasureExtractorMultiStep.java` — builds one `ProgressMeasures`
  per episode for the **after-episode** trainer: `sumRewards`/`nSteps` from
  `EpisodeGridInfo`; `tdError` = average of `|calculateValueTarget(ms) -
  read(state,action)|` over all steps; `tdBestAction` = average of
  `|calculateValueTarget(ms) - read(state)|` (i.e. vs. the *greedy* action's
  value, not the taken action's value) over all steps.
* `ProgressMeasuresExtractorDuring.java` — builds one `ProgressMeasures` per
  episode for the **during-episode** trainer: `tdError` = average of
  `|ReturnCalculator.calculateReturnAtTau(t, experiences) -
  read(state,action)|` over all steps (recomputed independently of the
  actual online updates, since those already happened with possibly-stale
  Q-values at recording time); `tdBestAction` hard-coded to `0.0` (not
  computed at all for this trainer).
* `PlottingFactoryMultiStep.java` — builds `PlotSettings` for the
  error-band / value-vs-horizon Java/XChart plots. Java-plotting-API
  ceremony only; no RL-behavioral content — translate as chapter-local
  Matplotlib helpers (per `CLAUDE.md`/ch3-ch5 precedent), not literally.

### CORE — reused unchanged (from `core.gridrl`, `core.foundation`, `core.plotting_rl`)

* `core.gridrl`: `StateGrid`, `ActionGrid`, `StateActionGrid`,
  `ExperienceGrid` (`.ofSarsa`), `EnvironmentGridI`,
  `StartStateGridSupplierI`, `StateActionMemoryGrid`, `ActionSelectorGrid`,
  `AgentGridParameters`, `EpisodeGridInfo`.
* `core.foundation.gadget.math.LogarithmicDecay`, `core.foundation.gadget.cond.Counter`.
* `core.plotting_rl.chart.GridAgentPlotter`,
  `core.plotting_rl.progress_plotting.*` (`RecorderProgressMeasures`,
  `ProgressMeasureEnum`, `ProgressMeasures`, and — Java-only —
  `PlotterProgressMeasures`, `ErrorBandSaverAndPlotter`).
* `core.learningutils.MyRewardListUtils.discountedSum(list, gamma)` — a
  small, generic weighted-dot-product helper (`sum(list[i] * gamma**i)`),
  used by `MultiStepResultsGeneratorGrid`.
* `core.plotting_core.plotting_2d.ErrorBandCreator` — Java-only XChart
  error-band chart builder, used by the hyperparameter-sweep runner.

### RUNNER — `src/run/java/ch6` (7 files, see section 3)

### TEST — `src/test/java/chapters/ch6` (9 files, see section 7)

## 3. Runnable examples

* **`RunnerTrainerStateActionControlAfterEpisodeSplitting`** — the
  recommended starting point per `docs/chapter-06.md`.
  `TrainerDependenciesFactorySplitting.learnPolicySplittingAfterEpis(
  backupHorizon=3, nEpisodes=1000, learningRateStart=0.1)` ->
  `TrainerStateActionControlAfterEpisode.of(deps).train()` -> prints the
  learned memory -> plots (a) state-value heat map, (b) greedy-policy grid,
  (c) three progress-measure line charts (`RETURN`, `TD_ERROR`, `N_STEPS`).
* **`RunnerStateActionControlDuringEpisodeSplitting`** — same problem,
  `TrainerDependenciesFactorySplitting.learnPolicySplittingDuringEpis(
  backupHorizon=3, nEpisodes=1000, learningRateStart=0.1)` ->
  `TrainerStateActionControlDuringEpisode`; same plot triplet. Comparing
  this runner's output against the after-episode one is the chapter's
  direct "update timing" comparison (per `docs/chapter-06.md`).
* **`RunnerTrainerStateActionControlAfterEpisodeTreasure`** /
  **`RunnerTrainerStateActionControlDuringEpisodeTreasure`** — same
  after/during pairing on
  `TrainerDependenciesFactoryTreasure.treasure(backupHorizon=10,
  nEpisodes=50_000, learningRateStart=0.1)`; same plot triplet (50,000
  episodes — a real training run, not a smoke test; a Python smoke test
  should use far fewer episodes).
* **`RunnerTrainerStatePredictorSplitting`** — `N_EPISODES=200`,
  `HORIZONS=[1,2,3,4,5]`, `N_SAMPLES=50`. For each horizon, runs 50
  independent `TrainerStatePredictor` instances (each built via
  `givenRandomPolicySplitting(horizon, 200, 0.1)`, i.e. the
  random-at-split, non-learning agent under **state prediction**, not
  control), collects `agent.read(StateGrid.of(0,1))` after training, and
  plots mean +/- std (as an error band) of that single state's estimated
  value vs. `backupHorizon` — demonstrating variance/bias reduction as
  horizon grows. Also saves the figure as a PNG and shows a Swing frame
  (Java-only concern).
* **`RunnerPredictorSplittingAnimation`** — `TrainerStatePredictor` driven
  with the live `AnimationSplit` (Swing) instead of the no-op default; not
  in scope for Python translation (see animation note above) beyond
  ensuring the underlying trainer still works with no animation supplied.
* **`RunnerPlotErrorState10VersusNstepsAndLearningRateSplitting`** — a
  hyperparameter sweep: `N_EPISODES=100`, `LEARNING_RATES=[0.001,0.01,0.1]`,
  `N_STEPS=[1,2,3,4,5,6]` (backup horizons), `N_SAMPLES=100`. For each
  learning rate, for each horizon, runs 100 independent
  `TrainerStateActionControlDuringEpisode` trainers (via
  `learnPolicySplittingDuringEpis(nSteps, 100, lr)`), records the
  **within-run mean of the RETURN trajectory** (`ListUtil.findAverage`
  over the recorder's `RETURN` measure across all 100 episodes of that run
  — i.e. one scalar summary per run, not the final-episode return), then
  aggregates mean/std of that scalar across the 100 samples. Plots one
  error-band line per learning rate, x-axis = backup horizon (`n`),
  y-axis = "Average return". (Title in the filename says "State 10" but
  the plotted quantity is actually the average return across training, not
  a specific state's value — the class/file name appears to be a
  misnomer/leftover from an earlier version; the actual y-axis label used
  in the plot itself is `"Average return"`, which is the authoritative
  description — report this filename/content mismatch, don't rename to
  match it.)

## 4. Required core dependencies

### Already translated in `src/core/` (reuse directly, no changes needed)

* `src/core/gridrl/state_grid.py`, `action_grid.py`, `state_action_grid.py`,
  `experience_grid.py` (`.of_sarsa`), `environment_grid.py`
  (`EnvironmentGridI` Protocol), `start_state_supplier_grid.py`
  (`StartStateSupplierGridI` Protocol), `state_action_memory_grid.py`
  (`StateActionMemoryGrid`), `action_selector_grid.py`
  (`ActionSelectorGrid`), `agent_grid_parameters.py`
  (`AgentGridParameters`), `episode_grid_info.py` (`EpisodeGridInfo`) —
  all already present and already exercised by chapters 3/4's Python code;
  ch6 needs no changes to any of these.
* `src/core/gadget/math/logarithmic_decay.py` (`LogarithmicDecay`),
  `src/core/gadget/cond/counter.py` (`Counter`) — used exactly as in
  chapters 3-5 for decay schedules and step counting.
* `src/core/plotting_rl/progress_plotting/` (`progress_measures.py`,
  `progress_measure_enum.py`, `recorder_progress_measures.py`) — already
  present; `ProgressMeasures` already has `td_error`/`td_best_action`
  fields (populated by later chapters per its own docstring — ch6 is one
  of the chapters that actually uses them).
* Chapter 3's `src/chapters/ch3/implem/environment_splitting_path.py`,
  `informer_splitting.py`, `environment_parameters_splitting.py`,
  `src/chapters/ch3/factory/environment_parameters_splitting_factory.py` —
  reused unchanged for the splitting examples. **Verified**: the Python
  default `valid_actions=[N, E, S]` already matches what the Java "learn"
  factory re-specifies as `[N, S, E]` (same set, different order — see
  section 2's note); no change needed to this chapter-3 module.
* Chapter 4's `src/chapters/ch4/implem/treasure/core/environment_treasure.py`,
  `environment_parameters_treasure.py`, `informer_treasure.py`,
  `src/chapters/ch4/implem/treasure/factory/environment_parameters_treasure_factory.py`,
  `src/chapters/ch4/implem/treasure/start_state_suppliers.py`
  (`StartStateSupplierTreasureMostLeft`) — reused unchanged for the
  treasure examples.
* `src/chapters/ch4/plotting/grid_agent_plotter.py` (`GridAgentPlotter`) —
  the base class `GridAgentPlotterMultiStep` extends in Java; in Python,
  per the `AgentGridI` vs. `AgentGridMultiStepI` interface mismatch (see
  below), this will need either a small multi-step-aware subclass/variant
  or a parametrized read-callback, not a literal `extends`.

### Missing — must be added

* **`core.learningutils.MyRewardListUtils.discountedSum(list, gamma)`** —
  no Python equivalent exists yet (`src/core/util/math_util.py` only has
  `sigmoid`/`clip`). This is a small, generically useful numeric helper
  (`sum(x_i * gamma**i for i, x_i in enumerate(list))`); only
  `discountedSum` is actually used by ch6 (`getReturns`,
  `discountedElements(Reverse)`, `cumulativeSum` are not called anywhere in
  this chapter's reachable code path — confirmed via direct read of every
  ch6 file above). Recommend adding **only** `discounted_sum` (not the
  whole `MyRewardListUtils` class) to `src/core/util/math_util.py` or a new
  `src/core/util/reward_util.py`, consistent with `CLAUDE.md`'s "do not
  translate unrelated core code" and the file's existing docstring style
  (small standalone functions, not a static-utility-class wrapper).
* **The multi-step training framework itself**
  (`chapters.ch6.domain.trainer_dep.*`, `trainers.*`) is chapter-owned per
  `docs/CODE_ORGANIZATION.md`'s `domain` convention — nothing in
  `docs/chapter-06.md`'s file lists this under `core`, and `docs/chapter-06.md`
  explicitly frames it as "chapters.ch6.domain is the generic multi-step
  framework" (chapter-scoped genericity, i.e. reusable *within* ch6 across
  its two environments, not necessarily promoted to `core`). The
  chapter-06 doc does note forward reuse by chapter 7
  ("chapter 6's own agents and multi-step trainer framework are used
  forward by chapter 7") — per the ch3/ch5 precedent ("don't invent
  infrastructure ahead of demonstrated need"), keep this in
  `src/chapters/ch6/domain/` for now; if a future `start-python 7` run
  needs to reuse it, promote at that point.

### Not needed (Java-only, no Python equivalent required)

* `core.plotting_core.plotting_2d.ErrorBandCreator`,
  `core.plotting_rl.progress_plotting.ErrorBandSaverAndPlotter`,
  `core.plotting_rl.progress_plotting.PlotterProgressMeasures` — the
  XChart-based charting layer. Per ch3-ch5 precedent (no `src/core`
  plotting layer exists), translate the *meaning* (mean +/- std error
  bands via `matplotlib`'s `fill_between`, following the exact pattern
  already established in `src/chapters/ch4/plotting/
  progress_measures_plotter.py`'s windowed-mean/std band) as chapter-local
  `src/chapters/ch6/plotting/` functions.
* `core.foundation.config.ConfigFactory` / `PathAndFile` — chart-saving
  path resolution specific to the Java project; not applicable (Python
  runners return `Axes`/figures and optionally call `plt.show()`, per
  established precedent).
* `core.foundation.gadget.timer.CpuTimer` — used only for elapsed-time
  logging in two runners; no RL-behavioral role, safe to drop or replace
  with a trivial `time.perf_counter()` if desired.
* `core.foundation.util.cond.ConditionalsUtil`,
  `core.foundation.util.collections.ListUtil`,
  `core.foundation.util.collections.List2ArrayConverterUtil` — thin
  Java-collections/branching ceremony (`executeIfTrue`, `findAverage`,
  list-to-array conversion for XChart); each usage is a one-line idiomatic
  Python equivalent (`if cond: ...`, `statistics.mean`/`sum(...)/len(...)`,
  plain lists/`numpy` arrays) at the call site, not worth a shared module.
* `chapters.ch6.implem_animation.AnimationSplit` and the Swing-based
  `RunnerPredictorSplittingAnimation` — animation, explicitly out of scope
  per `CLAUDE.md`.

## 5. Architecture / dependency flow

```
run (RunnerTrainerStateActionControlAfterEpisodeSplitting / ...Treasure, run/ch6)
  -> factory (TrainerDependenciesFactorySplitting / TrainerDependenciesFactoryTreasure)
    -> reused environment (ch3.EnvironmentSplittingPath / ch4.EnvironmentTreasure)
    -> implem agent (AgentGridMultiStep*Splitting / AgentGridMultiStepTreasure)
  -> domain.trainer_dep.core.TrainerDependenciesMultiStep  (bundles agent, env, params, decays)
  -> domain.trainers.after_episode / during_episode / state_predictor  (the training loop)
    -> domain.trainer_dep.episode_generator.EpisodeGeneratorGrid  (after_episode, state_predictor)
       domain.trainers.during_episode.ExperienceListCreator          (during_episode, inline stepping)
    -> domain.trainer_dep.result_generator.MultiStepResultsGeneratorGrid  (after_episode, state_predictor)
       domain.trainers.during_episode.MultiStepMemoryUpdater -> ReturnCalculator  (during_episode)
    -> agent.fit(...) [after_episode, state_predictor]  /  agent.getMemory().write(...) directly [during_episode]
  -> plotting (GridAgentPlotterMultiStep, progress-measure line charts, error bands)
```

Each runner picks one of the three trainers, builds it from a
`TrainerDependenciesMultiStep` produced by one of the two factories, calls
`train()`, then plots state values/policy and recorded progress measures
(or, for the sweep/predictor runners, an aggregated mean/std error band
instead of a single trained agent's plots).

## 6. Behavior that must be preserved

**The n-step return formula (`ReturnCalculator.calculateReturnAtTau`, used
by the during-episode path)**, for a given `tau` and full experience list:

```
stepFutureExp = tau + backupHorizon
G = sum_{k=tau}^{min(stepFutureExp-1, nStepsEpis-1)} gamma^(k-tau) * reward(k)
if stepFutureExp <= nStepsEpis - 1:   # i.e. NOT past the episode end
    (sn, an) = experience[stepFutureExp].(state, action)
    G += gamma^(stepFutureExp - tau) * agent.read(StateActionGrid(sn, an))
```

This is the standard n-step Sarsa target: sum of `backupHorizon` discounted
rewards from `tau`, plus a bootstrapped `Q(s,a)` `backupHorizon` steps ahead
**only if that step exists within the episode** (i.e. the episode hasn't
terminated by then) — if the episode ends before `stepFutureExp`, the
return is purely the (possibly truncated) discounted reward sum, with no
bootstrap term (a standard "return without a valid future state" case that
naturally happens for the last `backupHorizon` steps of every episode).

**The equivalent precomputed form (`MultiStepResultsGeneratorGrid` +
`AgentGridMultiStepI.calculateValueTarget`, used by the after-episode and
state-predictor paths)** is algebraically the same return, computed in two
stages: `MultiStepResultGrid.sumRewards = discountedSum(rewards[time :
min(idxEnd, nSteps)], gamma)` (a **0-indexed** discounted sum within the
window, i.e. `sum_k gamma^k * reward[time+k]`), then
`calculateValueTarget(ms) = ms.sumRewards + (ms.isStateFuturePresent() ?
gamma^backupHorizon... `. **Read the actual agent implementations
carefully here — this is a subtlety**: `AgentGridMultiStepLearnerPolicySplitting`
/ `AgentGridMultiStepTreasure`'s `calculateValueTarget` is:
`ms.sumRewards() + (present ? memory.read(stateFuture, actionFuture) : 0)`
— **no explicit `gamma^n` multiplier is applied to the bootstrap term in
the agent's own target calculation**, unlike `ReturnCalculator`'s explicit
`gamma^(stepFutureExp - tau)` factor. This is not a bug: because `gamma=1`
in **every** factory-produced `TrainerParametersMultiStepGrid` in this
chapter (`givenOptimalPolicySplitting`, `givenRandomPolicySplitting`,
`learnPolicySplittingAfterEpis`/`DuringEpis`, `TrainerDependenciesFactoryTreasure.treasure`
— all four call sites use `gamma=1` explicitly), `gamma^n == 1` always
and the missing multiplier is unobservable in every runner/test in this
chapter. **However**, `ReturnCalculator`'s explicit multiplier is exercised
directly by `TestMultiStepMemoryUpdater`'s `GAMMA_LOW=0.5` test cases (see
section 7) — i.e. the *general* n-step-return math (with `gamma != 1`) is
only correctly implemented in `ReturnCalculator`, not in the agents'
`calculateValueTarget`. A faithful Python translation must preserve **both**
code paths exactly as they are in Java (including the apparent asymmetry):
`ReturnCalculator` applies `gamma**(step_future_exp - tau)` to the bootstrap
term; the agents' own `calculate_value_target` do not apply any additional
gamma power to the bootstrap term beyond what's already baked into
`sum_rewards`'s within-window discounting. Do not "fix" the agents to add a
gamma multiplier — that would diverge from Java's actual behavior for any
future `gamma != 1` configuration, even though no *current* chapter-6
runner/test would observably differ either way.

**After-episode vs. during-episode update timing (the chapter's central
comparison)**:
* After-episode: build the *entire* episode's experience list first (using
  each step's evolving Q-values only for **action selection**, not for any
  update), then, in a single pass, apply first-visit updates for every step
  — so later-episode updates always see a Q-table that reflects the state
  *before* any of this episode's updates were applied (all updates use the
  same "snapshot" of Q, except that the `experiences` list, and hence the
  bootstrapped values used inside each update, is fixed before any writes
  happen — writes and the values they're computed from are decoupled
  within one episode... actually note: since `fit` is called sequentially
  and each `fit` call **does** mutate the shared memory, later updates
  within the same episode **do** see earlier updates' new values when they
  read a bootstrap target — this is standard sequential first-visit
  Sarsa(n), not batched-with-frozen-snapshot; only the **generation** of
  the episode (choosing actions and building the reward/next-state/next-
  action lists) happens before any updates, not the updates themselves).
* During-episode: as soon as `backupHorizon` steps have accumulated
  (`tau = step_count - backupHorizon >= 0`), the update for `tau` fires
  **immediately**, using the online-accumulated Q-values *at that moment*
  (which already reflect all updates for earlier `tau` values in the same
  episode) — so within-episode learning propagates faster/differently than
  the after-episode variant, even though both converge to similar
  asymptotic values (per `TestTrainerStateActionControlDuringEpisodeSplitting`
  and the chapter's pedagogical point).
* First-visit gating differs by variant: the after-episode trainer
  explicitly checks `EpisodeInfo.isFirstVisit(...)` before each update
  (skipping repeat visits to the same `(state,action)` within one episode);
  the during-episode trainer applies **every** `tau` in range unconditionally
  (no first-visit check at all) — this is a genuine algorithmic difference
  between the two variants, not just a timing difference, and must be
  preserved exactly (do not add a first-visit check to the during-episode
  path, and do not remove it from the after-episode path).

**`ExperienceListCreator`'s step counter is the dependencies' shared,
stateful `Counter`** (`dependencies.stepCounter()`, reset at the top of
each `createExperiences` call), while **`EpisodeGeneratorGrid` constructs
its own fresh, local `Counter.ofMaxCount(nStepsMax)`** every call instead
of using the shared one. Both enforce the same `nStepsMax` bound and reset
correctly per episode either way, so this is not an observable-behavior
divergence in this chapter's usage — but a Python translation choosing a
single shared counter-management pattern across both trainers (e.g. always
building a fresh counter locally, which is simpler and avoids relying on
mutable shared state) is an acceptable simplification **as long as
`nStepsMax` and the reset-per-episode semantics are preserved**; note this
as a deliberate simplification if taken, not a silent behavior change.

**`TrainerDependenciesMultiStep.getStepCounter()` returns a brand-new
`Counter` on every call** (not the stored `stepCounter` field) — this
method is in fact **never called anywhere** in the reachable ch6 code
(confirmed: no call site found in any domain/implem/plotting/run file) —
dead code in the Java source. A Python translation may simply omit this
method (or keep a straightforward equivalent) without needing to preserve
its odd "returns a fresh counter, ignoring the stored one" quirk, since
nothing depends on it.

**`TrainerStatePredictor` uses a fixed local `PROB_RANDOM = 0.1`
constant for exploration**, not the dependencies' own decaying
`probRandomAction` schedule (`dependencies.decProbRandomAction`/
`calcProbRandomActiont`) — the state predictor's episodes are generated
with a *constant* 10% random-action rate throughout training, regardless
of what `TrainerParametersMultiStepGrid.probRandomActionStartAndEnd` was
configured to. This is a deliberate, chapter-specific choice (state
*prediction* under a fixed exploring policy, as opposed to state-action
*control* where exploration should decay) — preserve the constant
`0.1`, do not wire it to the decaying schedule.

**`AgentGridMultiStepBestActionSplitting`/`RandomActionSplitting`'s
dummy-action memory encoding**: every `fit`/`read` call routes through a
fixed `DUMMY_ACTION = ActionGrid.E` regardless of the actual action
involved — this makes the underlying `StateActionMemoryGrid` behave as a
plain state-value memory (keyed on `(state, E)` always). This is by design
(these two agents follow a *fixed* rule-based/random policy and are only
used for **state prediction**, where only a state value is ever needed) —
preserve this dummy-action indirection exactly, rather than "simplifying"
to a genuine state-value memory type, since a Python port should keep the
same `AgentGridMultiStepI`-shaped interface across all four agents (so
`calculateValueTarget`/`read(s)`/`fit` work uniformly regardless of which
agent is plugged into a shared trainer).

**`MultiStepMemoryUpdater` (during-episode path) writes directly to
`agent.getMemory().write(...)`, bypassing `agent.fit(...)` and
`agent.calculateValueTarget(...)` entirely** — it always performs a plain
`Q(s,a) += lr * (G - Q(s,a))` state-action update via `StateActionMemoryGrid`,
regardless of which concrete agent is plugged in. This means the
during-episode trainer **only works correctly with agents whose memory is
a genuine `(state,action) -> value` map** (the two learner agents); it
would silently "work" but be semantically confused if pointed at the
dummy-action agents (not something any current runner/test does — only
`givenOptimalPolicySplitting`/`givenRandomPolicySplitting`, which use the
dummy-action agents, are ever paired with `TrainerStatePredictor`, never
with `TrainerStateActionControlDuringEpisode`; only `learnPolicySplittingAfterEpis`/
`DuringEpis` and `TrainerDependenciesFactoryTreasure.treasure` — both real
learner agents — are paired with the control trainers). Preserve this
direct-memory-write shape in `MultiStepMemoryUpdater`'s Python
translation (do not route it through `agent.fit`), since that's the actual
Java behavior, but it's worth flagging as an interface-abstraction leak
(section 10).

**`learnPolicySplittingAfterEpis`'s reward-move override
(`REWARD_MOVE_SMALL_PEN = -1e-2`) and `treasure(...)`'s combination of
`rewardAtFailPos=0.0` + `rewardMove=-1e-2`** are deliberate, chapter-6-
specific environment-parameter overrides distinct from chapters 3/4's own
defaults — must be reproduced exactly in the Python factories (small
negative per-step reward to encourage shorter paths under n-step Sarsa;
zeroed fail penalty for the treasure on-policy Sarsa variant, per the
Java source comment "no penalty for sarsa (on-policy learning)").

## 7. Existing Java tests

* `TestAgentGridMultiStepSplitting.java` — `AgentGridMultiStepBestActionSplitting`:
  `chooseAction` returns `N` at `(2,1)`, `E` elsewhere; unfitted `read`
  returns `0.0`; fitting `MultiStepResultGrid(state=(0,0), sumRewards=1.0,
  stateFuture=empty)` 1000 times with `lr=0.1` converges `read((0,0))` to
  `~1.0`; a two-step chained fit (`(1,0)` -> reward 1, no future; then
  `(0,0)` -> reward 1, future=`(1,0)`) converges `read((0,0))` to `~2.0`
  (bootstrap composition).
* `TestAgentGridMultiStepTreasure.java` — analogous coverage for
  `AgentGridMultiStepTreasure` (marked `@Disabled`/TODO "not using multi
  step for treasure" on two of its tests — the class itself carries a
  top-of-file TODO comment questioning its own relevance; port the
  **enabled** tests faithfully, and preserve (or explicitly note) the
  `@Disabled` status of the chained-bootstrap test rather than silently
  enabling it in Python, since the Java author explicitly disabled it).
* `TestEpisodeGenerator.java` — `EpisodeGeneratorGrid.generate(1.0)` (always
  random) on `givenOptimalPolicySplitting(1, 10_000, 0.1)`'s dependencies:
  episode has `>0` steps, ends in a transition to terminal, and
  `sumRewards` is (within tolerance) either `0` or `1` (the two possible
  goal rewards).
* `TestMultiStepMemoryUpdater.java` — the most detailed, hand-computed
  correctness test for `ReturnCalculator`'s n-step-return math via
  `MultiStepMemoryUpdater`, using a synthetic 6-step, all-reward-1 SARSA
  experience chain (states `(0,1)..(5,1)`, last step terminal). Covers:
  `backupHorizon=1` (`Q((1,1),E)` after `tau=1` update = `1.0`; `Q((0,1),E)`
  after `tau=0` update, which bootstraps off the just-updated `(1,1)`
  value, = `2.0`); `backupHorizon=3` (`Q((3,1),E)` after `tau=3` = `3.0`
  [3-step reward sum, no bootstrap since future exceeds episode];
  `Q((0,1),E)` after `tau=0`, bootstrapping off `(3,1)` = `6.0`; `Q((5,1),E)`
  after `tau=5` = `1.0`, truncated since only 1 reward remains in a 6-step
  episode); and **`gamma=0.5`** variants for both horizons pinning the
  exact discounted values (e.g. horizon-1 low-gamma: `Q((1,1))=1`,
  `Q((0,1))=1.5`; horizon-3 low-gamma: `Q((3,1)) = 1+0.5+0.25 = 1.75`,
  `Q((0,1)) = sum + gamma^3*sum`). **These are exact-value (not
  tolerance-based) assertions** on `LEARNING_RATE_ONE=1.0`, i.e. a full
  Bellman-style overwrite each update (no partial-learning-rate blending)
  — the single most important test to port literally, since it's the only
  place `gamma != 1` and the exact n-step return formula are pinned down
  numerically.
* `TestMultiStepResults.java` — plain builder/field tests for
  `MultiStepResultGrid` (`isStateFuturePresent()` true/false cases); no RL
  logic, straightforward dataclass-equivalent test.
* `TestMultiStepResultsGeneratorGrid.java` — `MultiStepResultsGeneratorGrid`
  against `givenOptimalPolicySplitting` at horizon 1 and horizon 5: result
  count matches experience count; for horizon 1, the second-to-last result
  has a present `stateFuture` (the last one doesn't); for horizon 5, *both*
  the second-to-last and last results have an *empty* `stateFuture`
  (horizon large enough that only the very end of a short episode falls
  outside it much earlier), and the last two results' `sumRewards` are
  equal (since the return-so-far propagates identically once no bootstrap
  term differs between them near the tail — verify this holds for
  whatever concrete splitting-path episode length results from the
  optimal policy; treat as a regression pin, not a law to re-derive).
* `TestTrainerStateActionControlAfterEpisodeTreasure.java` — **entirely
  `@Disabled`** (including `@BeforeEach`), with a class-level TODO "remove
  this test - not using multi step for treasure". Per `CLAUDE.md`
  ("do not delete failing tests, do not skip tests" — but this test is
  already disabled in the Java source itself, not something the Python
  port is choosing to skip): a Python port should likely **not** port this
  disabled test as an active test (there's no working assertion data to
  port — the parameterized values are commented-as-disabled placeholders,
  not verified expectations), but should note its existence/intent in a
  comment, consistent with the Java author's own decision to disable
  rather than delete it.
* `TestTrainerStateActionControlDuringEpisodeSplitting.java` — trains both
  `backupHorizon=1` and `backupHorizon=3` trainers (1000 episodes,
  `lr=0.1`) via `learnPolicySplittingDuringEpis`, then asserts (tolerance
  `0.1`): `read((0,1)) ~= 1.0`, `read((2,1)) ~= 1.0`, `read((4,0)) ~= 0.0`,
  `read((3,0)) ~= 0.0` for **both** horizons; state-action ordering
  (`read(s,E) > read(s,N)` at `(0,1)` and `(3,2)`) for both horizons; and a
  **relative** comparison — `|1 - value_hor3| < |1 - value_hor1|` at
  `(0,1)` — i.e. horizon 3 converges *closer* to the true value than
  horizon 1 within the same 1000-episode budget. This relative/comparative
  assertion is stochastic-policy-dependent (unseeded randomness) but should
  hold reliably given the tolerance and episode count; port with the same
  tolerance, don't tighten it.
* `TestTrainerStatePredictor.java` — trains `backupHorizon=1` and `=3`
  predictors (1000 episodes, `lr=0.1`) via `givenOptimalPolicySplitting`
  (fixed rule-based policy, not learned), asserts `read((0,1)) ~= 1.0` and
  `read((2,2)) ~= 1.0` (tolerance `0.3`) for horizon 1, and the same
  relative "horizon 3 is closer to 1.0 than horizon 1" comparison as above.

## 8. Plotting behavior

**Grid state-value / policy heat maps (`GridAgentPlotterMultiStep`, used by
all four control-trainer runners)** — same semantics as chapters 3/4's
grid plots: state-value heat map shows `agent.read(state)` per cell
(terminal/wall cells show a no-decision marker), policy grid shows the
greedy action (`agent.chooseActionNoExploration(state)`) as an
arrow/label per cell. Reuse `src/chapters/ch4/plotting/grid_agent_plotter.py`'s
existing pattern; the only addition needed is a small adapter (or an
optional `read`/`choose_action` parameter) so it can be driven by a
`AgentGridMultiStepI`-shaped agent instead of `AgentGridI`, since the two
interfaces have different method names/shapes for these two operations but
identical *purpose*.

**Progress-measure line charts (`RETURN`, `TD_ERROR`, `N_STEPS` vs.
episode, used by all four control-trainer runners)** — same semantics as
chapters 3-5's progress plots (already present as
`src/chapters/ch4/plotting/progress_measures_plotter.py`'s
`plot_progress_measure`, windowed mean +/- std smoothing). X-axis: episode
index. Y-axis: the named measure (return = discounted episode reward sum;
TD error = average absolute n-step TD error over the episode's steps;
N_STEPS = episode length). Reuse this existing function directly — no new
plotting code needed for this part.

**State-value-vs-horizon error band (`RunnerTrainerStatePredictorSplitting`)**
— x-axis: backup horizon `n` (values 1-5); y-axis: "Value state (x,y)=(0,1)"
(label taken directly from `PlottingFactoryMultiStep.getFrameSettings`
call site); single series (mean +/- std band across 50 independent training
runs per horizon). Demonstrates that larger horizons produce
lower-variance (tighter band) and less-biased (mean closer to the true
value of 1.0) state-value estimates. No legend needed (single series).

**Average-return-vs-horizon-and-learning-rate error bands
(`RunnerPlotErrorState10VersusNstepsAndLearningRateSplitting`)** — x-axis:
backup horizon `n` (values 1-6); y-axis: "Average return" (label from
`ErrorBandSaverAndPlotter.getSettings` call site); **three series**, one
per learning rate (`0.001, 0.01, 0.1`), each a mean +/- std band across 100
independent 100-episode training runs. Legend shown (`SHOW_LEGEND=true`),
labeled by learning-rate value (`Double.toString(lr)`). Demonstrates the
combined effect of backup horizon and learning rate on average training
return within a fixed, short (100-episode) training budget.

**No shared `src/core` plotting layer for error bands exists yet** — this
chapter is the first to need a mean+/-std-vs-x-axis-category error-band
plot (as opposed to chapters 3-5's mean+/-std-vs-episode-window smoothing,
which is a different x-axis semantic — window index vs. hyperparameter
value). Recommend a small, chapter-local
`src/chapters/ch6/plotting/error_band_plotter.py` function
(`plot_error_band(ax, x_values, means, stds, label=None)` using
`ax.plot(...)` + `ax.fill_between(x, mean-std, mean+std, alpha=...)`,
following the exact fill_between idiom already established in
`progress_measures_plotter.py`) reusable by both the state-predictor sweep
and the hyperparameter sweep, rather than duplicating the band-drawing
logic in each runner.

## 9. Suggested Python files

Core (new):
* `src/core/util/math_util.py` (extend) or new
  `src/core/util/reward_util.py` — `discounted_sum(values: list[float],
  gamma: float) -> float`.

Chapter 6 domain (`src/chapters/ch6/domain/`):
* `agent/agent_grid_multi_step.py` — `AgentGridMultiStepI` (Protocol).
* `trainer_dep/trainer_dependencies_multi_step.py` — `TrainerDependenciesMultiStep`
  (dataclass, mirroring `src/core/gridrl/trainer_grid_dependencies.py`'s
  shape/precedent but chapter-local since this framework isn't (yet)
  promoted to `core` — see section 4), `TrainerParametersMultiStepGrid`
  (small dataclass: `n_steps_max, n_episodes, gamma,
  learning_rate_start_and_end, prob_random_action_start_and_end,
  backup_horizon`).
* `trainer_dep/return_calculator.py` — `ReturnCalculator.calculate_return_at_tau(tau, experiences)`.
* `trainer_dep/episode_generator.py` — `EpisodeGeneratorGrid.generate(prob_random)`.
* `trainer_dep/episode_info.py` — `EpisodeInfo` (or fold its handful of
  methods directly into free functions over `list[ExperienceGrid]`, since
  Python doesn't need the wrapper-class ceremony — judgment call, but the
  Java class has enough distinct methods that keeping it as a small
  dataclass-with-methods is probably clearer for 1:1 comparison, per
  `CLAUDE.md`'s "should remain easy for book readers to compare").
* `trainer_dep/multi_step_result.py` — `MultiStepResultGrid` (frozen
  dataclass), `MultiStepResultsGrid` (thin list wrapper or just use a plain
  `list[MultiStepResultGrid]` directly — likely simplifiable, since Python
  lists already provide everything `MultiStepResultsGrid` adds beyond
  `__repr__`).
* `trainer_dep/multi_step_results_generator.py` — `MultiStepResultsGeneratorGrid.generate(experiences)`.
* `trainers/after_episode.py` — `TrainerStateActionControlAfterEpisode`.
* `trainers/during_episode.py` — `TrainerStateActionControlDuringEpisode`,
  `ExperienceListCreator`, `MultiStepMemoryUpdater` (or fold the smaller
  helpers into the trainer module — three tiny, tightly-coupled classes;
  judgment call to keep separate for 1:1 Java comparison vs. merge for
  Python simplicity).
* `trainers/state_predictor.py` — `TrainerStatePredictor` (Python version
  can likely drop the `animation` parameter entirely, or keep an optional
  `on_step`/`on_episode` callback pair if a lightweight hook is still
  wanted for future extensibility — no current caller needs a real
  animation).

Chapter 6 implem (`src/chapters/ch6/implem/`):
* `splitting/agent.py` — `AgentGridMultiStepBestActionSplitting`,
  `AgentGridMultiStepRandomActionSplitting`,
  `AgentGridMultiStepLearnerPolicySplitting`.
* `splitting/start_state_supplier.py` — `StartStateGridSupplierMostLeftSplitting`.
* `treasure/agent.py` — `AgentGridMultiStepTreasure`.
* `factory/agent_factory.py` — `AgentGridMultiStepFactory` equivalent
  (4 factory functions).
* `factory/trainer_dependencies_factory_splitting.py` — the four
  `givenOptimalPolicySplitting`/`givenRandomPolicySplitting`/
  `learnPolicySplittingAfterEpis`/`learnPolicySplittingDuringEpis` functions.
* `factory/trainer_dependencies_factory_treasure.py` — `treasure(...)`.

Chapter 6 plotting (`src/chapters/ch6/plotting/`):
* `grid_agent_plotter_multi_step.py` — small adapter/subclass over ch4's
  `GridAgentPlotter` for the `AgentGridMultiStepI` interface shape.
* `error_band_plotter.py` — shared mean+/-std-vs-x-axis-category band
  plotting helper (see section 8).

Runners (`run/ch6/`):
* `runner_trainer_state_action_control_after_episode_splitting.py`
* `runner_state_action_control_during_episode_splitting.py`
* `runner_trainer_state_action_control_after_episode_treasure.py`
* `runner_trainer_state_action_control_during_episode_treasure.py`
* `runner_trainer_state_predictor_splitting.py`
* `runner_plot_error_state10_versus_nsteps_and_learning_rate_splitting.py`
  (keep the Java filename's literal name for traceability even though its
  content is the average-return sweep, not a "state 10" value — see
  section 3's note; alternatively rename with a code comment cross-
  referencing the original Java class, judgment call for the converter).
* (Animation runner `RunnerPredictorSplittingAnimation` — not translated,
  per section 2's animation note.)

Tests (`tests/chapters/ch6/`, plus one `tests/core/` addition):
* `tests/core/util/test_discounted_sum.py` (or wherever `discounted_sum`
  lands) — small pinned examples matching the Java docstring's own
  examples (`[10,10,10], df=0.5 -> 10+5+2.5=17.5`).
* `tests/chapters/ch6/test_agent_grid_multi_step_splitting.py` (mirrors
  `TestAgentGridMultiStepSplitting`).
* `tests/chapters/ch6/test_agent_grid_multi_step_treasure.py` (mirrors the
  **enabled** subset of `TestAgentGridMultiStepTreasure`; note the
  Java-disabled chained-bootstrap case in a comment rather than silently
  enabling/porting it as active).
* `tests/chapters/ch6/test_episode_generator.py` (mirrors `TestEpisodeGenerator`).
* `tests/chapters/ch6/test_multi_step_memory_updater.py` (mirrors
  `TestMultiStepMemoryUpdater` **exactly**, including the `gamma=0.5`
  cases — this is the chapter's most important correctness pin).
* `tests/chapters/ch6/test_multi_step_results.py` (mirrors `TestMultiStepResults`).
* `tests/chapters/ch6/test_multi_step_results_generator_grid.py` (mirrors
  `TestMultiStepResultsGeneratorGrid`).
* `tests/chapters/ch6/test_trainer_state_action_control_during_episode_splitting.py`
  (mirrors `TestTrainerStateActionControlDuringEpisodeSplitting`, same
  tolerances).
* `tests/chapters/ch6/test_trainer_state_predictor.py` (mirrors
  `TestTrainerStatePredictor`, same tolerances).
* No test needed for `TestTrainerStateActionControlAfterEpisodeTreasure`
  (entirely Java-`@Disabled`, no verified expectations to port — see
  section 7); consider a small **new**, from-scratch smoke test for
  `TrainerStateActionControlAfterEpisode` on the treasure environment at a
  reduced episode count instead, since the after-episode + treasure
  combination otherwise has zero test coverage in this chapter.

## 10. Risks and ambiguities

* **Asymmetric gamma-power handling between `ReturnCalculator` (during-
  episode path) and the agents' own `calculateValueTarget` (after-episode
  / state-predictor paths).** Section 6 — `ReturnCalculator` applies an
  explicit `gamma^(stepFutureExp - tau)` to the bootstrapped value;
  `AgentGridMultiStepLearnerPolicySplitting`/`AgentGridMultiStepTreasure`/
  `AgentGridMultiStepBestActionSplitting`'s `calculateValueTarget` do not
  apply any additional gamma power beyond what's baked into the
  already-windowed `sumRewards`. Unobservable in this chapter since every
  factory hardcodes `gamma=1`, but a real, literal Java behavior
  difference that must be preserved as-is (not "fixed" to be consistent)
  in case gamma is ever varied by a later chapter reusing this framework.
  Flagged per `CLAUDE.md`'s "if documentation and Java code disagree,
  report the inconsistency" spirit (here, an internal Java inconsistency
  between two supposedly-equivalent return computations, not a doc/code
  mismatch) — recommend a code comment in the Python translation pointing
  at this exact asymmetry so a future contributor doesn't "fix" it in only
  one place.
* **`MultiStepMemoryUpdater` bypasses `agent.fit`/`agent.calculateValueTarget`
  entirely, writing directly to the agent's memory.** Section 6 — makes the
  during-episode trainer implicitly depend on the concrete agent exposing a
  genuine `(state,action)->value` memory (true for both learner agents,
  never actually exercised with the dummy-action agents by any current
  runner/test). A Python translation should preserve this direct-write
  shape (it's real Java behavior, and changing it to `agent.fit(...)` would
  be an architecture change beyond a translation's scope per `CLAUDE.md`),
  but should note the abstraction leak in a comment.
* **`RunnerPlotErrorState10VersusNstepsAndLearningRateSplitting`'s filename/
  class name says "State10" but the plotted quantity is average return, not
  a state value.** Section 3 — likely a leftover/misleading name from an
  earlier version of the runner; the actual Java behavior (and the
  y-axis label used) is unambiguous ("Average return"). Report as a
  documented Java naming inconsistency; translate the *actual* behavior
  (average return vs. horizon/learning-rate), and consider a code comment
  cross-referencing the odd Java name if the Python filename is kept
  literal for traceability.
* **`TrainerDependenciesMultiStep.getStepCounter()` is dead code** (returns
  a fresh `Counter`, ignoring the stored field; never called anywhere in
  ch6). Section 6 — safe to omit or simplify in Python without needing to
  preserve its exact (odd, unused) semantics.
* **`EpisodeGeneratorGrid` uses a fresh local step counter; `ExperienceListCreator`
  uses the dependencies' shared, stateful step counter.** Section 6 — both
  produce identical bounding/reset behavior in this chapter's usage, but a
  Python translation should pick one consistent pattern deliberately (and
  document the choice) rather than silently importing the Java
  inconsistency without comment.
* **`learnPolicySplittingDuringEpis`'s self-overriding `probRandomActionStartAndEnd`
  call** (overrides to the same value it already has) — likely dead/defensive
  code, not a bug; safe to simplify away in Python (or keep literally for
  traceability) — low-stakes judgment call for the converter.
* **Only `TestMultiStepMemoryUpdater` exercises `gamma != 1`** anywhere in
  this chapter's Java test suite — every other test (and every runner) uses
  `gamma=1`. This means the general n-step-return math (for
  `gamma != 1`) is verified *only* through the during-episode
  (`ReturnCalculator`) path, never through the after-episode/state-predictor
  (`calculateValueTarget`) path, at any `gamma` other than 1 — reinforcing
  the first risk item above: the Python port has zero test coverage
  (inherited from Java) confirming the after-episode path's bootstrap-term
  gamma-handling is even correct for `gamma != 1`, only that it's
  byte-for-byte consistent with what Java actually computes (which is what
  a translation should reproduce regardless).
* **`TestAgentGridMultiStepTreasure`'s and
  `TestTrainerStateActionControlAfterEpisodeTreasure`'s Java-side
  `@Disabled`/TODO comments** ("not using multi step for treasure", "remove
  this test") suggest the Java authors themselves considered some of this
  treasure-specific test coverage stale or not fully trusted. A Python
  port should treat these as signals to double-check behavior independently
  (e.g. via a small new smoke test) rather than either blindly porting
  disabled assertions as active, or skipping treasure coverage entirely.
