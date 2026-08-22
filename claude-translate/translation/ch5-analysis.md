# Chapter 5 Analysis (Java -> Python)

Analysis only. No Python or Java files were created or modified.

## 1. Chapter purpose

Chapter 5 introduces **Monte Carlo (MC) policy evaluation**: instead of
bootstrapping off an estimated next-state value every step (chapter 3's
TD-style fitting), the code generates a **whole episode**, then walks
**backwards** through it accumulating the discounted return, and applies a
**first-visit** update toward that observed return using a decaying
learning rate. The chapter defines a small, reusable MC framework
(`EnvironmentMcI`, `PolicyMcI`, episode generation, first-visit state/
state-action evaluators) and applies it to three problems:

* **`walk`** — a 1-D random walk with a fail end (x=1, reward -1) and a
  terminal-non-fail end (x=5, reward +1), evaluated under a purely random
  fixed policy. State-*value* evaluation (`StatePolicyEvaluationMc`).
* **`dice`** — a push-your-luck dice game (throw to add a random 1-6 to a
  running sum, or stop; failing if sum > 8; terminal after 2 throws),
  evaluated with a **fully random** behavior policy (see risk note in
  section 6) using state-*action*-value evaluation
  (`StateActionPolicyEvaluationMc`).
* **`splitting`** — the splitting-path grid world **reused from chapter 3**
  via an adapter (`SplittingPathAdapter`) rather than reimplemented, used
  to directly compare MC evaluation's fitting-error curve against chapter
  3's TD-style evaluator on the same environment/policy.

RL concepts demonstrated: Monte Carlo prediction (state-value and
state-action-value), first-visit vs. every-visit distinction (this chapter
implements **first-visit only**), full-episode backward return
accumulation (`G_t = gamma*G_{t+1} + r_t`), a decaying learning rate,
MC vs. TD convergence-speed/shape comparison on the same environment, and
reuse of chapter 3's environment through a thin adapter rather than
duplicating grid/state logic.

## 2. Relevant Java files

### Domain (generic MC framework, shared by all 3 implementations) — CHAPTER

`chapters.ch5.domain`:

* `environment/EnvironmentMcI.java` — `name()`, `step(state, action) -> StepReturnMc`.
* `environment/StateMcI.java`, `ActionMcI.java` — empty marker interfaces
  (Python: `Protocol`/structural typing, or simply no shared base needed
  since implementations are duck-typed via `equals`/`hashCode`).
* `environment/ParametersMcI.java` — `isTerminalNonFail(state)`, `isFail(state)`.
* `environment/StartStateSupplierI.java` — `environmentName()`, `getStartState()`.
* `environment/StepReturnMc.java` — record `(sNext, isFail, isTerminal, reward)`.
* `environment/ExperienceMc.java` — record `(state, action, stepReturn)`, `.of(...)` factory.
* `memory/StateMemoryMcI.java` — `read(state)`, `write(state,value)`, `isEmpty()`, `isPresent(state)`, `size()`.
* `memory/StateActionMemoryMcI.java` — same shape, keyed by `(state,action)`.
* `memory/StateActionMcI.java` — empty marker (only `StateActionDice` implements it in ch5).
* `policy/PolicyMcI.java` — one method: `chooseAction(state) -> ActionMcI`.
* `episode_generator/EpisodeGeneratorI.java` / `EpisodeGenerator.java` — `generate(stateStart)`:
  loop `action = policy.choose(state); sr = env.step(state,action); experiences.add(...); state = sr.sNext()` until `sr.isTerminal()`.
  **No step cap** — an episode that never reaches a terminal state loops
  forever (see risk note, section 10; the three concrete environments all
  terminate almost surely, but the generator itself has no guard).
* `policy_evaluator/EvaluatorDependencies.java` — builder-style record
  bundling `startStateSupplier`, `episodeGenerator`, `stateMemory`,
  `stateActionMemory` (only one of the two memories is populated per
  evaluator type — `StatePolicyEvaluationMc` reads/writes `stateMemory`
  only, `StateActionPolicyEvaluationMc` reads/writes `stateActionMemory`
  only), `learningRate` (a `LogarithmicDecay`), `settings`
  (`EvaluatorSettings`), `errorList` (a mutable `List<Double>` — the
  fitting-error trace, appended to during `evaluate()`).
* `policy_evaluator/EvaluatorSettings.java` — record `(startAndEndLearningRate: Pair<Double,Double>, gamma, nIterations, probRandomAction)`;
  `.of(lr, gamma, n)` sets `probRandomAction=0.0`; `.ofRandomActionAlso(lr, gamma, n, p)` sets it explicitly (used by dice, `p=1.0`).
  `getDecayingLearningRate()` builds a `LogarithmicDecay.of(lrStart, lrEnd, nIterations)`.
* `policy_evaluator/ExperiencesInfo.java` — `isFirstVisit(state, listPosition, experiences)`:
  finds the **earliest** index in the *whole* episode where `state` occurs
  (`IntStream...findFirst().orElse(0)`) and returns whether `listPosition`
  equals that index. Called once per experience during the **backward**
  walk, so "first visit" here really means "first (i.e. earliest,
  forward-chronological) occurrence in this episode" even though the loop
  iterates backwards — translate literally: scan forward for the first
  matching state, compare to the current backward-loop index.
* `policy_evaluator/StatePolicyEvaluationMc.java` / `StateActionPolicyEvaluationMc.java` —
  the evaluation loop itself (see section 6 for the exact algorithm/update rule).

### Implem — CHAPTER

**`walk`** (`chapters.ch5.implem.walk`):
* `EnvironmentWalk.java` — `step`: `xNext = clip(x + deltaX, xMin, xMax)`; `isFail`/`isTerminal` from `RandomWalkParameters`; `reward = isTerminal ? rewardAtTerminalPos(stateNext) : 0`. Requires `parameters instanceof RandomWalkParameters` (a `Preconditions.checkArgument`, since `EnvironmentWalk.of` takes the generic `ParametersMcI`).
* `StateWalk.java` — wraps `VariablesWalk(x: int)`; `x()` package-private (fine to make public in Python); `equals`/`hashCode` by `x`.
* `ActionWalk.java` — enum `W(deltaX=-1,"←")`, `E(deltaX=+1,"→")`; `toString()` returns the arrow; `.random()` picks uniformly via `RandUtil`.
* `RandomWalkParameters.java` — builder record-like class: `terminalNonFailsStates: Set<StateWalk>`, `failStates: Set<StateWalk>`, `xMin`, `xMax`; constants `R_FAIL=-1`, `R_TERMINAL_NON_FAIL=1.0`, `NON_TERMINAL_POSITIONS=[2,3,4]`; `rewardAtTerminalPos(s) = isFail(s) ? R_FAIL : R_TERMINAL_NON_FAIL`.
* `VariablesWalk.java`, `WalkActionProperties.java` — trivial value records.
* `MemoryWalk.java` — `HashMap<StateWalk,Double>` state-value memory, default `0.0`.
* `PolicyMcWalk.java` — `chooseAction(state)` **ignores** `state` entirely and always returns `ActionWalk.random()` — this is a fully random fixed policy (not epsilon-greedy, not learned).
* `StartStateSupplierWalk.java` — `StateWalk.of(RandUtil.getRandomIntNumber(min(NON_TERMINAL_POSITIONS), max(NON_TERMINAL_POSITIONS)))`, i.e. `getRandomIntNumber(2, 4)`. `RandUtil.getRandomIntNumber(min,max)` samples `[min,max)` (confirmed by reading `RandUtil.java` directly: `(int)((Math.random()*(max-min))+min)`), so this **only ever returns 2 or 3, never 4** even though `NON_TERMINAL_POSITIONS = [2,3,4]` lists three positions — flagged as a real Java quirk in section 10 (start state x=4 is listed as a valid non-terminal position but is never actually sampled as a start state).

**`dice`** (`chapters.ch5.implem.dice`):
* `EnvironmentDice.java` — `T` (throw) adds a random `[minScore,maxScore]` (`RandUtil.getRandomIntNumber(1,7)`, i.e. 1..6 inclusive) to `sum` and increments `count`; `S` (stop) adds nothing, ends the episode. On fail (`sum>8`), the next state's `sum` is reset to `0` (but `count` still increments) — i.e. a failed throw doesn't preserve the over-8 sum in the resulting state, it resets to `StateDice.of(0, newCount)`. `isTerminal = action.isStopThrowing() || isTerminalNonFail(newState) || isFail`. Reward: `isTerminal ? newState.sum() : 0` — **note this reads `newState.sum()`, which is `0` on a fail transition** (since the fail branch resets sum to 0) — so a failed game's reward is actually `0`, not a negative/penalty value; only a successful stop or a natural 2-throw cutoff yields a positive `sum`-valued reward. This is a real, non-obvious behavior: **failing costs nothing extra beyond the sum earned so far being discarded** (reward 0 at fail, not negative).
* `StateDice.java` — wraps `VariablesDice(sum,count)`; `isValid()`: `(count==0 && sum==0) || (count==1 && 1<=sum<=6)` — used only by the runner's plotting code to skip printing impossible cells (e.g. `count=1, sum=0` never occurs).
* `ActionDice.java` — enum `T, S`; `T.increaseInSum(sum)=sum`, `S.increaseInSum(sum)=0`; `T.deltaCount()=1`, `S.deltaCount()=0`; `.random()` uniform over `{T,S}`.
* `DiceParameters.java` — `isTerminalNonFail: count>=2`; `isFail: sum>8`; `minScore=1`, `maxScore=6`.
* `VariablesDice.java` — trivial record.
* `StateActionMemoryDice.java` — `HashMap<StateActionDice,Double>`; **default value on read-miss is `sampler.generateSample()`** from `NormalSampler(mean=4.0, std=0.0)` — since `std=0.0`, `random.gauss(4.0, 0.0)` always returns exactly `4.0`, so this is a **deterministic** optimistic-initialization default of `4.0`, dressed up as a (currently degenerate) stochastic sampler. Preserve the `NormalSampler`-based default literally (don't silently simplify to a plain constant `4.0`), since the mean/std are configurable constants that a later chapter or variant could change.
* `StateActionDice.java` — `(state,action)` pair, `equals`/`hashCode` by both fields.
* `PolicyDice.java` — epsilon-style: `isRandomAction()` if `Math.random() < settings.probRandomAction()`, picks `ActionDice.random()`; else picks whichever of `T`/`S` has the higher memorized value (`>`, ties go to `S` since `valueThrow > valueStop` is false on a tie). **In the actual runner, `probRandomAction=1.0`, and `Math.random()` is always `< 1.0` (range `[0,1)`), so `isRandomAction()` is always true** — the "greedy" branch (`getBestActionDice`) is never exercised by `DiceDependenciesFactory.dice()`/`RunnerPolicyEvaluationDice`. This is effectively **pure random-policy MC evaluation**, not an epsilon-greedy exploring policy, despite the class being named/structured for the latter. Flagged in section 10 — a faithful Python port must not "fix" this into a genuinely-epsilon-greedy policy; translate the mechanism as-is (it just happens to be unreachable at `probRandomAction=1.0`).
* `StartStateSupplierDice.java` — always `StateDice.start()` = `(sum=0, count=0)`.
* `StateMemoryDice.java` — a **separate** state-only memory (`HashMap<StateDice,Double>`), used **only** by the runner's plotting step to project the learned state-*action* values down to a per-action state-value grid for the heat map (not used during evaluation itself; the Java doc comment literally says "A bit unnecessary due to the existence of StateActionMemoryDice, but needed by the semi-generic class ValueMemoryMcPlotter").

**`splitting`** (`chapters.ch5.implem.splitting`) — reuses chapter 3's `EnvironmentSplittingPath`/`InformerSplitting`/`EnvironmentParametersSplitting`/policies, does **not** reimplement grid logic:
* `EnvironmentSplittingMc.java` — wraps a `SplittingPathAdapter`; `step` delegates through it. **Bug/inconsistency**: the instance method `name()` returns the string literal `"splitting"` (lowercase), while the static field `EnvironmentSplittingMc.NAME = "Splitting"` (capitalized) is what every start-state supplier's `environmentName()` actually returns. No code in ch5 currently cross-checks `environment.name()` against a supplier's `environmentName()` (unlike ch4's `TrainerGridDependencies.isCorrectEnvironmentNamesForParameters()`), so this case mismatch is currently inert, but should be reported per CLAUDE.md's "report the inconsistency" guidance rather than silently normalized.
* `StateSplittingMc.java` / `ActionSplittingMc.java` — thin wrappers around `core.gridrl.StateGrid` / `core.gridrl.ActionGrid`.
* `SplittingPathAdapter.java` — the reuse bridge: converts `StateSplittingMc`/`ActionSplittingMc` <-> `StateGrid`/`ActionGrid`, calls chapter 3's `EnvironmentSplittingPath.step`, converts the `StepReturnGrid` result back to `StepReturnMc`.
* `PolicyMcSplittingOptimal.java` / `PolicyMcSplittingRandom.java` — wrap chapter 3's `SplittingPathPolicyOptimal`/`SplittingPathPolicyRandom`, converting state/action types through the adapter.
* `StartStateSupplierMostLeftSplitting.java` — fixed `StateSplittingMc.of(0,1)`.
* `StartStateSupplierRandomSplitting.java` — rebuilds chapter 3's parameters/informer **fresh on every call** and picks a uniformly random state from `informer.getAllStates()` (same "recompute every call" pattern already flagged in the ch3/ch4 analyses).
* `StateMemorySplitting.java` — `HashMap<StateSplittingMc,Double>` state-value memory, default `0.0`.

**`converter`**:
* `StateTypeConverter.java` — `toDice`/`toWalk`/`toSplit(StateMcI) -> concrete type`, throwing `IllegalArgumentException` on type mismatch. Used by each implementation's memory class to safely downcast before hashing.

### Factory — CHAPTER

* `WalkDependenciesFactory.java` — `LEARNING_RATE=0.001` (constant, start==end so the "decay" is degenerate/flat), `EvaluatorSettings.of(Pair(0.001,0.001), gamma=1, nIterations=10_000)`; wires `EnvironmentWalk`, `PolicyMcWalk`, `MemoryWalk`, `StartStateSupplierWalk`.
* `GridParametersWalkFactory.java` — **contains a real Java bug**: `.xMax(1).xMax(5)` (should almost certainly be `.xMin(1).xMax(5)`) — the builder call sets `xMax` twice (second wins, `xMax=5`) and never sets `xMin`, which therefore defaults to Java's `int` default `0`. **Verified harmless in practice**: `EnvironmentWalk.step` is only ever invoked from states {2,3,4} (the only reachable non-terminal states, per `StartStateSupplierWalk` and the fail/terminal states at 1/5), and `MathUtil.clip(x-1, 0, 5)` vs. `clip(x-1, 1, 5)` produce identical results for all `x` in `{2,3,4}` (minimum candidate is `1`, never clipped by either bound) — so the bug does not change any observable value in the walk example as currently used. Still, translate the *intended* parameters (`xMin=1, xMax=5`) since that's what the constants (`R_FAIL` at x=1, `R_TERMINAL_NON_FAIL` at x=5) clearly imply, and flag the Java typo/bug explicitly rather than reproducing `xMin=0` "faithfully" — CLAUDE.md's spirit is to preserve *observable behavior*, and both choices are observably identical here, so prefer the non-buggy, semantically-correct value and note the discrepancy.
* `DiceDependenciesFactory.java` — `LR_START=0.1, LR_END=0.01, GAMMA=1.0, N_ITERATIONS=10_000, PROB_RANDOM_ACTION=1.0` (see the `PolicyDice` note above — this makes the whole run a pure-random-policy MC evaluation).
* `SplittingDependenciesFactory.java` — `LEARNING_RATE=0.001` (flat, like Walk), `nIterations=10_000`; `optimalPolicy(settings)` and `createSplittingRandomPolicy(settings)`, both wiring `EnvironmentSplittingMc` + `StartStateSupplierMostLeftSplitting` + `StateMemorySplitting`, differing only in policy (`PolicyMcSplittingOptimal` vs `PolicyMcSplittingRandom`). **Only `optimalPolicy` is actually used** by the one runner that references this factory, and even then with its start-state supplier overridden (see section 3).
* `GridProperties.java` — small record describing a rectangular sub-grid layout for heat-map cell placement (`nCols, startCol, startRow, nRows`, plus `getXData()/getYData()` arrays and `getEmptyValueData()`); reused (near-identically) by both `HeatMapWithTextFactoryWalk` and `HeatMapWithTextFactoryDice`. Pure plotting-layout helper, no RL semantics.
* `HeatMapWithTextFactoryWalk.java` / `HeatMapWithTextFactoryDice.java` — build a text-annotated heat-map chart from the learned memory (see section 8 for exact cell-layout semantics — the Walk one uses an odd `x+(y-1)*100` indexing trick to render a 3-row-tall single-strip display).

### Runner — CHAPTER (`src/run/java/ch5`, 3 files, see section 3)

### Test — TEST (`src/test/java/chapters/ch5`, 4 files, see section 7) — **Walk-only**; no Java tests exist for the `dice` or `splitting` implementations in this chapter.

## 3. Runnable examples

* **`RunnerPolicyEvaluationWalk`** — the simplest entry point.
  `WalkDependenciesFactory.produce()` -> `StatePolicyEvaluationMc.of(dep).evaluate()`
  -> `HeatMapWithTextFactoryWalk.produce(memory, cfg)` -> save/show. No
  return value beyond side effects (prints elapsed time, saves+shows one
  heat-map PNG of the learned per-state values).
* **`RunnerPolicyEvaluationDice`** — `DiceDependenciesFactory.dice()` ->
  `StateActionPolicyEvaluationMc.of(dep).evaluate()` -> two outputs:
  (1) two heat maps (one per action T/S) built by projecting the learned
  `stateActionMemory` into a `StateMemoryDice` per action (only for
  "valid" `(sum,count)` combinations, via `StateDice.isValid()`, iterating
  `count in [0,1], sum in [0,6]`), saved via `HeatMapWithTextFactoryDice`;
  (2) a line chart of the MC fitting error vs. iteration, smoothed with a
  `MovingAverage(windowLength=2500)` over the raw `errorList`. **Bug**: the
  heat-map save call uses `ConfigFactory.pathPicsConfig().ch9()` (chapter
  9's picture output folder), not `.ch5()` — almost certainly a copy-paste
  mistake; the TD-error chart correctly uses `.ch5()`. Not behaviorally
  relevant to a Python port (Python has no per-chapter file-save-path
  config to replicate per ch3/ch4 precedent — plotting functions should
  just return `Axes`), but worth flagging as a documented Java
  inconsistency.
* **`RunnerPlotErrorVersusIterationForSplittingPath`** — the
  chapter's most direct MC-vs-TD comparison:
  * MC side: `SplittingDependenciesFactory.optimalPolicy(settings)`
    **with `startStateSupplier` overridden** (via the record's `.with*`
    wither) to `StartStateSupplierRandomSplitting` instead of the
    factory's own default `StartStateSupplierMostLeftSplitting` — run
    through `StatePolicyEvaluationMc`, `n_iterations=20_000`,
    `learning_rate` constant `0.01`.
  * TD side: chapter 3's own `EnvironmentSplittingPath` +
    `SplittingPathPolicyOptimal` + `PolicyEvaluatorSplittingPath` +
    `StartStateSupplierGridRandomSplitting` (chapter 3's *own* random
    supplier, a different class from ch5's `StartStateSupplierRandomSplitting`
    but functionally the same "random valid state" idea) + `StateValueMemoryGrid`,
    `nFits=10_000`.
  * Both error lists are truncated to the first `10_000` entries
    (`N_FITS_MAX_PLOTTING`) and smoothed with `MovingAverage(windowLength=100)`,
    then plotted as two lines ("Monte carlo" vs. "Policy evaluation") on
    one chart, x-axis = iteration/fit index, y-axis = smoothed absolute
    fitting error. **This assumes the MC run's `errorList` accumulates at
    least 10,000 entries within its 20,000 episodes** (each episode
    contributes at most a handful of first-visit entries — for the
    splitting grid, likely 1-2 per episode since the optimal/random policy
    reaches a terminal state in very few steps — so 20,000 episodes should
    comfortably produce >=10,000 entries, but this is an implicit
    assumption a Python port should verify, not silently rely on).

All three non-animated runners follow the pattern established in ch2/ch3/ch4:
build dependencies via a factory -> call `.evaluate()` -> build a plot via a
chapter-local plotting function -> `plt.show()`. A faithful Python
translation should mirror ch3/ch4's `main(..., show=True) -> (dependencies, ax)`
runner shape.

## 4. Required core dependencies

### Already translated in `src/core/` (reuse directly, no changes needed)

* `src/core/gadget/math/logarithmic_decay.py` — `LogarithmicDecay.of(start,end,time_end).calc_out(t)`; used exactly as in chapter 3 for the decaying (here mostly-flat) learning rate. Note `calc_out` raises `ValueError` if `t > time_end` — since `EvaluatorSettings.nIterations` is used both as the `Counter`'s max **and** as `LogarithmicDecay`'s `time_end`, and the evaluator calls `calc_out(counter.get_count())` with `count` ranging `0..n_iterations-1` (before increment), this is always within bounds — safe, but worth a comment when translating (an off-by-one here would raise).
* `src/core/gadget/cond/counter.py` — `Counter.of_max_count(n)`, `.is_not_exceeded()`, `.increase()`, `.count` — matches Java's `Counter.ofMaxCount(nIterations)` used to drive both `evaluate()` loops exactly (`while counter.is_not_exceeded(): ...; counter.increase()`).
* `src/core/gadget/normal_distribution/normal_sampler.py` — `NormalSampler(mean, std_dev).generate_sample()` — needed for `StateActionMemoryDice`'s default-value sampler (`NormalSampler(4.0, 0.0)`).
* `src/core/gridrl/state_grid.py`, `action_grid.py`, `step_return_grid.py`, `informer_grid_params.py`, `state_value_memory_grid.py` — needed by the `splitting` implementation via reuse of chapter 3's environment; all already present and already used by the existing chapter-3 Python code.
* Chapter 3's own Python modules (`src/chapters/ch3/implem/environment_splitting_path.py`, `informer_splitting.py`, `environment_parameters_splitting.py`, `src/chapters/ch3/policies/splitting_path_policy.py` [`SplittingPathPolicyOptimal`, `SplittingPathPolicyRandom`], `src/chapters/ch3/factory/environment_parameters_splitting_factory.py`, `src/chapters/ch3/implem/start_state_suppliers.py`) — all already translated; chapter 5's `splitting` package is a thin adapter over these, so no chapter-3 changes are needed, only new adapter code in `src/chapters/ch5/implem/splitting/`.

### Missing — must be added

* **`core.foundation.gadget.math.MovingAverage`** (`src/core/gadget/math/moving_average.py`, new) — a small sliding-window average: fixed-length deque, `add_value(v)` pushes and (if at capacity) pops-then-averages, `get_filtered(in_list) -> list[float]` maps a whole list through `add_value`. Read directly from Java (`core/foundation/gadget/math/MovingAverage.java`): window grows to `length_window` then slides; `average()` returns `0` if the window is currently empty (only possible before the first `add_value` call, not reachable via `get_filtered` on a non-empty input). Used by **both** `RunnerPolicyEvaluationDice` (window 2500) and `RunnerPlotErrorVersusIterationForSplittingPath` (window 100) to smooth the raw per-fit error lists before plotting — this is genuine shared, chapter-generic plotting-support code (Java places it under `core.foundation.gadget.math`, sibling to the already-translated `LogarithmicDecay`), not chapter-5-specific; recommend `src/core/gadget/math/moving_average.py` alongside `logarithmic_decay.py`.
* **The MC domain framework itself** (`chapters.ch5.domain`) — this is chapter-owned per `docs/CODE_ORGANIZATION.md`'s `domain` convention (chapter-specific RL concepts), not `core`, and the chapter-05 doc confirms it: "the chapter defines a small, reusable Monte Carlo framework" as part of *chapter 5's own* code, not `core`. Unlike ch4's `TrainerGridDependencies`/`AgentGridI` (which the doc explicitly frames as `core.gridrl`, shared across chapters 4-7), nothing in `docs/chapter-05.md`'s "Shared Code" section lists `EnvironmentMcI`/`PolicyMcI`/`EpisodeGenerator`/`StatePolicyEvaluationMc` etc. under `core` — they stay in `chapters/ch5/domain`. (No later-chapter doc was checked for reuse of `EnvironmentMcI` et al.; if a later `start-python` run for another chapter turns out to need this MC framework, it should be promoted to `core` at that point, not preemptively here — consistent with the ch3/ch4 precedent of "don't invent infrastructure ahead of demonstrated need.")

### Not needed (checked, not used by ch5, or explicitly out of scope)

* `core.foundation.gadget.timer.CpuTimer` — used only for `timer.printInMs()` logging in both `RunnerPolicyEvaluationWalk`/`Dice`; no RL-behavioral role. Per the ch4 precedent, safe to drop (or trivially inline `time.perf_counter()` in the runner if elapsed-time printing is wanted).
* `core.plotting_core` / `core.plotting_rl.chart` (`ChartSaver`, `ManyLinesChartCreator`, `HeatMapWithStringTextInCellsCreator`, `ManyLinesFactory`) — the generic XChart-based charting layer. Per the established ch3/ch4 precedent (no `src/core` plotting layer exists yet; chapter-local Matplotlib functions are preferred), translate the *meaning* of these plots as chapter-local `src/chapters/ch5/plotting/` functions, not a literal port of the XChart API.
* `core.foundation.config.ConfigFactory` / `PathAndFile` — chart-saving path resolution, specific to the Java project's file-output convention; not applicable to the Python runner shape (`plt.show()` + return `Axes`, per ch3/ch4 precedent).
* `core.gridrl.StateValueMemoryGrid` — already listed above as "already translated"; only needed for the *TD side* of `RunnerPlotErrorVersusIterationForSplittingPath` (chapter 3's own evaluator), not for anything in ch5's own `domain`/`implem` code.

## 5. Architecture / dependency flow

```
run (RunnerPolicyEvaluationWalk / RunnerPolicyEvaluationDice, src/run/java/ch5)
  -> factory (WalkDependenciesFactory / DiceDependenciesFactory)
    -> implem (EnvironmentWalk|EnvironmentDice, PolicyMcWalk|PolicyDice, MemoryWalk|StateActionMemoryDice, StartStateSupplierWalk|Dice)
      -> domain.environment (EnvironmentMcI, StepReturnMc, ExperienceMc, ParametersMcI)
    -> domain.episode_generator.EpisodeGenerator
      -> domain.policy.PolicyMcI
  -> domain.policy_evaluator (StatePolicyEvaluationMc / StateActionPolicyEvaluationMc)
    -> generates N episodes via EpisodeGenerator, applies first-visit MC backward-return updates
       with a core.gadget.math.LogarithmicDecay-driven learning rate, appends abs(error) to errorList
  -> factory (HeatMapWithTextFactoryWalk / HeatMapWithTextFactoryDice) [-> chapter-local plotting in Python]
    -> core.gadget.math.MovingAverage (dice's TD-error chart only)

run (RunnerPlotErrorVersusIterationForSplittingPath, src/run/java/ch5)
  -> factory.SplittingDependenciesFactory (MC side)
    -> implem.splitting (EnvironmentSplittingMc -> SplittingPathAdapter -> chapters.ch3.implem.EnvironmentSplittingPath)
    -> implem.splitting.PolicyMcSplittingOptimal -> chapters.ch3.policies.SplittingPathPolicyOptimal
  -> domain.policy_evaluator.StatePolicyEvaluationMc (MC error curve)
  -- in parallel --
  -> chapters.ch3.implem.splitting_path_problem (EnvironmentSplittingPath, PolicyEvaluatorSplittingPath, StartStateSupplierGridRandomSplitting, StateValueMemoryGrid) (TD error curve)
  -> both curves smoothed via core.gadget.math.MovingAverage, plotted together
```

`chapters.ch5.implem.splitting` is a pure adapter layer: it introduces no
new grid mechanics, only type conversion (`StateSplittingMc`/`ActionSplittingMc`
<-> chapter 3's `StateGrid`/`ActionGrid`) and delegation. The Python
translation should preserve this shape exactly — a small
`splitting_path_adapter.py` module that imports chapter 3's already-
translated environment/policies, not a reimplementation.

## 6. Behavior that must be preserved

**The core MC update rule (identical shape in both `StatePolicyEvaluationMc`
and `StateActionPolicyEvaluationMc`, differing only in which memory is
read/written)**: for each of `n_iterations` episodes:
1. `state_start = start_state_supplier.get_start_state()`
2. `experiences = episode_generator.generate(state_start)` (forward simulation to termination)
3. Walk the experience list **backwards** (`i = len-1 .. 0`), maintaining a running
   `sum_rewards = gamma*sum_rewards + exp.step_return.reward` (this **is** the
   discounted return-to-go, accumulated back-to-front — standard MC return calculation).
4. For each experience, check `is_first_visit(exp.state, i, experiences)` — **first visit is
   determined by earliest forward-chronological index in the whole episode**, evaluated at
   every backward step (not precomputed once) — translate `ExperiencesInfo.isFirstVisit`
   literally (linear scan for earliest matching state index, compare to current `i`).
5. If first-visit: `value_old = memory.read(state[, action])`; `lr = learning_rate.calc_out(iteration_index)`;
   `memory.write(state[, action], value_old + lr * (sum_rewards - value_old))`; append
   `abs(sum_rewards - value_old)` to `error_list`. **The error recorded is the pre-update TD-style
   error (target minus old value, before applying the learning-rate step)** — same convention
   already used by chapter 3's `PolicyEvaluatorSplittingPath.fit`.
6. `error_list` is **cleared at the start of `evaluate()`**, not accumulated across multiple calls — calling `evaluate()` twice on the same dependencies resets the trace.

**Learning rate / iteration indexing**: `learning_rate.calc_out(iteration_index)` is indexed
by the **episode/iteration counter** (`counter.get_count()`, i.e. `0..n_iterations-1`), not by
any within-episode step index — the learning rate decays once per whole episode, held constant
for every first-visit update within that episode's backward pass. This matches chapter 3's/4's
"decay indexed by outer iteration, not inner step" pattern.

**No step cap in `EpisodeGenerator.generate`**: unlike chapter 4's trainers (which cap steps
via `TrainerGridDependencies.notTerminalStateAndNotTooManySteps`), chapter 5's episode generator
loops until `sr.isTerminal()` with **no maximum-steps guard**. This is safe for all three
concrete environments here (Walk terminates almost surely via a symmetric random walk with
absorbing barriers; Dice terminates after at most 2 throws by construction — `count>=2` is
terminal; Splitting reuses chapter 3's grid, which terminates in a bounded number of steps under
both the optimal and random policies) — but a literal Python translation should **not** silently
add a step cap "for safety," since Java doesn't have one and none of the three concrete uses
need it; note this as a latent risk only if a *future* chapter reuses `EpisodeGenerator` with a
policy/environment pair that doesn't terminate.

**Walk's reward/terminal shape**: `reward = is_terminal ? (is_fail(s_next) ? -1.0 : +1.0) : 0.0`
— confirmed directly against `TestEnvironmentWalk`'s parameterized cases (`2,W -> 1,-1.0,fail,terminal`;
`4,E -> 5,+1.0,not-fail,terminal`; all four intermediate transitions `0.0,not-fail,not-terminal`).

**Dice's reward/terminal shape**: `isTerminal = action==S || count_next>=2 || sum_next>8`;
on a fail transition the *state*'s sum resets to 0 (`StateDice.of(0, newCount)`), and since
`reward = isTerminal ? newState.sum() : 0`, a **failed** game's reward is `0` (not negative) —
the "penalty" for busting is purely the lost potential sum, there is no separate negative
reward term. Do not introduce a negative fail-reward under the assumption busting should be
penalized — Java's actual behavior is reward-of-zero-on-fail.

**Dice's behavior policy is effectively pure-random in the shipped runner**: `PolicyDice`'s
`probRandomAction` comparison (`Math.random() < probRandomAction`) with `probRandomAction=1.0`
(from `DiceDependenciesFactory`) means the "greedy" branch is unreachable in practice (`Math.random()`
never returns exactly `1.0`) — the whole `RunnerPolicyEvaluationDice` example evaluates a **uniformly
random T/S policy**, not an epsilon-greedy one, despite the class's structure suggesting otherwise.
Preserve this mechanism (the `<` comparison and the `probRandomAction=1.0` constant) exactly; do not
"fix" the runner to use a smaller `probRandomAction` under the assumption the greedy branch was meant
to be exercised — that would produce different (and un-verified-against-Java) learned values.

**Splitting's random start-state supplier rebuilds parameters/informer on every call** (both
ch5's own `StartStateSupplierRandomSplitting` and, on the TD side, chapter 3's
`StartStateSupplierGridRandomSplitting`) — same "recompute every call" pattern already flagged
and preserved in the chapter-3 Python translation; keep it, don't cache/hoist the parameters
construction out of `get_start_state()`.

**`RunnerPlotErrorVersusIterationForSplittingPath` overrides the MC dependencies' start-state
supplier** after building them via `optimalPolicy(settings)` (which internally wires
`StartStateSupplierMostLeftSplitting`) — the `.withStartStateSupplier(StartStateSupplierRandomSplitting.create())`
call replaces it with the random supplier for this specific comparison. A Python translation using
an immutable dataclass for `EvaluatorDependencies` should support an equivalent "with"/replace
pattern (e.g. `dataclasses.replace`) to mirror this override, matching ch3's `EvaluatorDependencies`
being a plain mutable `@dataclass` (simplest to just reassign the field, or use `dataclasses.replace`
for parity with the Java `@With` wither).

## 7. Existing Java tests

* `ParamMcTestDecoder.java` — a shared parameterized-test decoder helper (`ofWalk`, `ofSplitting`),
  not itself a test; decodes CSV rows into `(state, action, sNext, reward, isFail, isTerminal)`
  tuples for `TestEnvironmentWalk`. A Python port can use a simple tuple/dataclass fixture instead
  of reproducing this decoder class literally, but should preserve the parameterized test **data**
  exactly (see below).
* `TestEnvironmentWalk.java` — parameterized `EnvironmentWalk.step` cases (all six transitions
  from `x in {2,3,4}` with both actions): `2,W->1,r=-1.0,fail=T,term=T`; `2,E->3,r=0.0,fail=F,term=F`;
  `3,W->2,r=0.0,F,F`; `3,E->4,r=0.0,F,F`; `4,W->3,r=0.0,F,F`; `4,E->5,r=1.0,F,T`. These six cases
  fully pin down Walk's step semantics and should be ported exactly (same inputs/outputs).
* `TestMemoryWalk.java` — `MemoryWalk.create()` starts empty; `read` on a missing state returns
  `DEFAULT_VALUE` (`0.0`); `write` then `read` round-trips; two independent states don't collide.
* `TestPolicyEvaluationWalk.java` — runs the full `StatePolicyEvaluationMc` via
  `WalkDependenciesFactory.produce()` (10,000 iterations, flat lr=0.001, gamma=1) and asserts the
  converged values with tolerance `1e-1`: `value(x=2) ~= -0.5`, `value(x=3) ~= 0.0`, `value(x=4) ~= 0.5`
  — this is the classic linear-interpolation result for a symmetric random walk between a -1 and a
  +1 absorbing boundary (values -1, -0.5, 0, 0.5, 1 at x=1..5) and is a genuine convergence/correctness
  test (stochastic policy, tolerance-based assertion — same style as ch4's convergence tests, needs the
  same tolerance-based, non-exact-value approach in Python since the policy is randomized and unseeded).

**No Java tests exist for `dice` or `splitting`** in `src/test/java/chapters/ch5` — a Python
test-writer should add basic step/reward/terminal coverage for `EnvironmentDice` (e.g. throw
increasing sum/count, stop ending the episode, busting resetting sum to 0 with reward 0,
terminal-after-2-throws) and for the `splitting` adapter (e.g. that stepping through
`EnvironmentSplittingMc` produces the same result as stepping through chapter 3's
`EnvironmentSplittingPath` directly, given equivalent state/action conversion) even though there's
no literal Java test to port, per CLAUDE.md's "add small behavioral tests when useful."

## 8. Plotting behavior

**Walk heat map (`HeatMapWithTextFactoryWalk`, used by `RunnerPolicyEvaluationWalk`)**: a
`GridProperties(startCol=1, nCols=6, startRow=0, nRows=3)` layout — but the **cell-to-state**
mapping is an unusual trick: `state = StateWalk.of(x + (y-1)*100)`. For `y=1` (the middle of the
3 plotted rows), this is just `StateWalk.of(x)` for `x in [1,6]` — the real 1-D walk positions 1-5
(plus an unused 6). For `y=0` and `y=2` (top/bottom rows), the encoded x-values (`x-100`, `x+100`)
never match any real `StateWalk` in the memory, so `mem.isPresent(state)` is always `false` there
and those cells print `"."`. **Net effect: this is a 1-row-of-data heat map padded with two blank
rows above/below purely for visual framing** (so the walk positions render as a horizontal strip
rather than a single-pixel-tall row) — a Python translation should reproduce this *visual effect*
(one real row of labeled values framed by blank rows) via straightforward Matplotlib layout (e.g.
a 1xN row of text-annotated cells, optionally padded), not by literally reproducing the `+/-100`
encoding trick, which is Java-plotting-API ceremony rather than meaningful data. Y-axis: not
meaningful (single real row); x-axis: walk position (1-5, positions 1 and 5 are the fail/terminal
ends, shown for reference even though they're never in `memory` since `evaluate()` only writes
values for states actually visited as *non-terminal* first-visits, i.e. `x in {2,3,4}` only —
positions 1 and 5 will always show `"."` too, since MC only ever updates the memory for the
argument to `stateMemory.write(state,...)` and terminal states are never the `state` field of a
first-visit-eligible experience... actually terminal states here are always `s_next`, never
`exp.state()`, since episodes end immediately upon reaching one — confirm this holds and that only
{2,3,4} ever appear with values, matching `TestPolicyEvaluationWalk`'s assertions covering exactly
those three positions).

**Dice heat maps (`HeatMapWithTextFactoryDice`, used by `RunnerPolicyEvaluationDice`)**: two
separate heat maps, one for action `T` and one for `S`, each a `GridProperties(startCol=0, nCols=7,
startRow=0, nRows=2)` grid where the **y-axis is `count` (0 or 1)** and the **x-axis is `sum`
(0-6)** — i.e. this plots `state_action_memory.read(StateDice.of(sum,count), action)` for every
`(sum,count)` combination in that range, skipping (printing `"."` for) combinations where
`StateDice(sum,count).isValid()` is false (namely `count=1` with `sum` outside `1..6`, and any
`count=0` with `sum!=0`). Per-action value: the learned expected final score from that state if the
agent takes the labeled action right now. Educational meaning: since `probRandomAction=1.0` (see
section 6), these are really "expected outcome from choosing T (or S) once and then continuing
uniformly at random," not a value under a good/optimal policy.

**TD-error-vs-iteration line chart (`RunnerPolicyEvaluationDice`)**: single line ("Monte Carlo"),
x-axis = fit index (after `MovingAverage` smoothing over a window of 2500), y-axis = smoothed
absolute fitting error (`|target - old_value|` at each first-visit update). Purely a
convergence-diagnostic plot, no legend needed (styler disables it) since there's only one series.

**MC-vs-TD comparison line chart (`RunnerPlotErrorVersusIterationForSplittingPath`)**: two lines
("Monte carlo" vs "Policy evaluation"/TD) on one chart, x-axis = iteration/fit index (both
`MovingAverage`-smoothed with window 100, truncated to the first 10,000 raw entries), y-axis =
smoothed absolute fitting error. This is the chapter's headline comparison plot: shows MC's
error curve (noisier, since each update is a whole-episode Monte Carlo return) against TD's error
curve (smoother, single-step bootstrapped updates) on the *same* environment/policy pair, which is
the direct pedagogical point of the chapter (per `docs/chapter-05.md`: "the example that most
directly demonstrates the reuse relationship with chapter 3").

**No shared `src/core` plotting layer exists yet** (ch3/ch4 precedent) — recommend chapter-local
Matplotlib functions in `src/chapters/ch5/plotting/` (heat-map cell layout + the two line-chart
comparisons), consistent with ch3's/ch4's judgment call. `MovingAverage` itself, however,
**does** belong in `src/core` (see section 4) since it's a small, generically-useful numeric
utility, not plotting-API glue.

## 9. Suggested Python files

Core (new):
* `src/core/gadget/math/moving_average.py` — `MovingAverage` (sliding-window average / `get_filtered`).

Chapter 5 domain (`src/chapters/ch5/domain/`):
* `environment/environment_mc.py` — `EnvironmentMcI` (Protocol), `StepReturnMc` (frozen dataclass), `ExperienceMc` (frozen dataclass + `.of(...)`), `ParametersMcI` (Protocol), `StartStateSupplierI` (Protocol). (`StateMcI`/`ActionMcI` marker interfaces likely don't need a literal Python equivalent — Python's duck typing plus each state/action class implementing its own `__eq__`/`__hash__` is sufficient; a `Protocol` with no methods adds little.)
* `memory/state_memory_mc.py` — `StateMemoryMcI` (Protocol).
* `memory/state_action_memory_mc.py` — `StateActionMemoryMcI` (Protocol), `StateActionMcI` (marker, likely unneeded as above).
* `policy/policy_mc.py` — `PolicyMcI` (Protocol).
* `episode_generator/episode_generator.py` — `EpisodeGenerator` (`EpisodeGeneratorI` Protocol optional; a single concrete class is likely sufficient since there's exactly one implementation).
* `policy_evaluator/evaluator_dependencies.py` — `EvaluatorDependencies` (mutable dataclass, per ch3's precedent, since `error_list` and the memories are mutated during `evaluate()`).
* `policy_evaluator/evaluator_settings.py` — `EvaluatorSettings` (dataclass; `of(...)`/`of_random_action_also(...)` factories; `get_decaying_learning_rate()`).
* `policy_evaluator/experiences_info.py` — `is_first_visit(state, list_position, experiences)`.
* `policy_evaluator/state_policy_evaluation_mc.py`, `state_action_policy_evaluation_mc.py` — the two evaluator classes.

Chapter 5 implem (`src/chapters/ch5/implem/`):
* `walk/environment_walk.py`, `state_walk.py`, `action_walk.py`, `random_walk_parameters.py`, `memory_walk.py`, `policy_mc_walk.py`, `start_state_supplier_walk.py`.
* `dice/environment_dice.py`, `state_dice.py`, `action_dice.py`, `dice_parameters.py`, `state_action_memory_dice.py`, `state_action_dice.py`, `policy_dice.py`, `start_state_supplier_dice.py`, `state_memory_dice.py`.
* `splitting/environment_splitting_mc.py`, `state_splitting_mc.py`, `action_splitting_mc.py`, `splitting_path_adapter.py`, `policy_mc_splitting_optimal.py`, `policy_mc_splitting_random.py`, `start_state_supplier_most_left_splitting.py`, `start_state_supplier_random_splitting.py`, `state_memory_splitting.py`.
* `converter/state_type_converter.py` — `to_dice`/`to_walk`/`to_split` (or fold directly into each memory class's read/write, since Python doesn't need a shared downcast helper the way Java's type system does — judgment call for chapter-converter).

Chapter 5 factory (`src/chapters/ch5/factory/`):
* `walk_dependencies_factory.py`, `grid_parameters_walk_factory.py` (using the corrected `xMin=1,xMax=5`, with the Java bug noted in a comment).
* `dice_dependencies_factory.py`.
* `splitting_dependencies_factory.py`.
* `grid_properties.py` (or fold directly into the plotting module, since it's purely a plotting-layout helper with no reuse outside ch5's two heat-map factories).

Chapter 5 plotting (`src/chapters/ch5/plotting/`):
* `heat_map_walk.py`, `heat_map_dice.py` — text-annotated heat maps (Matplotlib `imshow`+`text`, following `src/chapters/ch3/plotting/state_value_memory_plotter.py`'s established pattern).
* `error_vs_iteration_plotter.py` (or similar) — the smoothed-error line-chart helper shared by both `RunnerPolicyEvaluationDice` and `RunnerPlotErrorVersusIterationForSplittingPath` (single-line and two-line variants).

Runners (`run/ch5/`):
* `runner_policy_evaluation_walk.py`, `runner_policy_evaluation_dice.py`, `runner_plot_error_versus_iteration_for_splitting_path.py`.

Tests (`tests/chapters/ch5/`, plus `tests/core/`):
* `tests/core/gadget/math/test_moving_average.py` (new, no direct 1:1 Java test file, but core behavior worth pinning — window growth, sliding average, `get_filtered` matching a hand-computed example).
* `tests/chapters/ch5/test_environment_walk.py` (mirrors `TestEnvironmentWalk`'s six parameterized cases exactly).
* `tests/chapters/ch5/test_memory_walk.py` (mirrors `TestMemoryWalk`).
* `tests/chapters/ch5/test_policy_evaluation_walk.py` (mirrors `TestPolicyEvaluationWalk`'s tolerance-based convergence assertions: `value(2)~=-0.5, value(3)~=0.0, value(4)~=0.5`, `TOL=1e-1`).
* `tests/chapters/ch5/test_environment_dice.py` (new — throw/stop/bust/terminal-after-2-throws coverage).
* `tests/chapters/ch5/test_environment_splitting_mc.py` (new — adapter round-trips chapter 3's environment correctly for a few state/action pairs).
* `tests/chapters/ch5/test_experiences_info.py` (new — small, direct unit test of `is_first_visit`'s "earliest forward index" semantics, since it's easy to get backwards).

## 10. Risks and ambiguities

* **`GridParametersWalkFactory.produce()`'s `.xMax(1).xMax(5)` typo.** Section 2/6 — almost
  certainly meant `.xMin(1).xMax(5)`; as built, `xMin` silently defaults to Java's `int` default
  `0`. Verified this has **zero observable effect** given the actual reachable state set
  (`{2,3,4}` as sources of `step()` calls, with fail/terminal absorbing at `1`/`5`) — both
  `xMin=0` and `xMin=1` produce identical `clip()` results for every case actually exercised.
  Recommend translating with the evidently-intended `xMin=1` (matching the chapter's actual
  1-D-walk-from-1-to-5 semantics) while flagging the Java source typo explicitly, rather than
  reproducing the accidental `xMin=0` "for literalness" — since CLAUDE.md's translation
  principle is preserving *behavior*, and both values behave identically here, prefer the
  semantically correct one.
* **`StartStateSupplierWalk` never samples `x=4`.** Section 2 — `RandUtil.getRandomIntNumber(2,4)`
  is `[2,4)` (confirmed from `RandUtil.java` source), so only `{2,3}` are ever chosen as start
  states even though `NON_TERMINAL_POSITIONS=[2,3,4]` lists three positions. `x=4` *is* still
  reachable (and updated) via transitions from `x=3` during episodes, so `TestPolicyEvaluationWalk`'s
  assertion about `value(4)` still gets exercised and converges correctly — but as a *start* state,
  `x=4` is dead. Translate `random.randint`/`randrange` to match Java's exclusive-upper-bound
  semantics exactly (`random.randrange(2, 4)`, not `random.randint(2, 4)`), preserving this quirk
  rather than "fixing" it to include `x=4` as a possible start.
* **`PolicyDice`'s greedy branch is unreachable given `probRandomAction=1.0`.** Section 6 — the
  shipped `RunnerPolicyEvaluationDice` example evaluates a fully-random behavior policy, not an
  epsilon-greedy one, despite `PolicyDice`'s structure (and the chapter-05 doc's description,
  "evaluated with an epsilon-random exploring policy") suggesting otherwise. This is either a
  deliberate pedagogical choice (fully-random exploration guarantees full state-action coverage
  for a first pass at MC state-action evaluation) or an unintentional parameter choice — either
  way, the Java behavior is unambiguous and should be translated as-is; **do not** lower
  `probRandomAction` to make the greedy branch reachable, as that would produce different,
  un-verified-against-Java learned values. If desired, a Python test could directly unit-test
  `PolicyDice`'s branch logic at a smaller `probRandomAction` to at least pin the *mechanism*
  (separately from the runner's actual configured behavior).
* **`EnvironmentSplittingMc.name()` returns `"splitting"` while `EnvironmentSplittingMc.NAME`
  (used by all splitting start-state suppliers) is `"Splitting"`.** Section 2 — a case-mismatch
  bug. Currently inert (nothing in ch5 cross-validates these two strings, unlike ch4's
  `TrainerGridDependencies` consistency check), but should be reported per CLAUDE.md's "if
  documentation and Java code disagree, report the inconsistency" spirit (here it's an
  internal Java naming inconsistency rather than a doc/code mismatch, but the same
  report-don't-silently-fix principle applies) rather than silently unified in the Python port.
* **`RunnerPolicyEvaluationDice`'s heat-map save path uses chapter 9's picture folder
  (`ConfigFactory.pathPicsConfig().ch9()`) instead of chapter 5's.** Section 3 — a likely
  copy-paste bug in the Java runner. Not applicable to the Python port (no per-chapter
  file-save-path config exists per ch3/ch4 precedent — Python runners return `Axes` and
  optionally call `plt.show()`), but worth flagging as a documented Java inconsistency per
  CLAUDE.md.
* **`EpisodeGenerator.generate` has no step cap.** Section 6 — safe for all three concrete
  environments as currently used (all terminate almost surely / by construction), but a future
  chapter reusing this exact `EpisodeGenerator` with a non-terminating policy/environment pair
  would hang. Not a chapter-5 bug to fix now (Java doesn't guard against it either), just a
  latent risk to be aware of if `EpisodeGenerator` is ever reused beyond chapter 5.
* **`RunnerPlotErrorVersusIterationForSplittingPath`'s implicit "at least 10,000 first-visit
  entries from 20,000 episodes" assumption.** Section 3 — both the MC and TD error lists are
  hard-truncated to `errorList[:10_000]` before smoothing; if the splitting environment's optimal
  or random policy produced fewer than 10,000 total first-visit MC entries within 20,000 episodes
  (implausible given the grid's small size and short episode length, but not verified here), the
  Java code would throw an `IndexOutOfBoundsException` / Python would need an equivalent guard or
  slice-safe truncation (`errorList[:min(10_000, len(errorList))]`) — recommend the Python port
  use a safe slice rather than a hard index, even though Java uses `subList(0, N)` unconditionally,
  since raising on a shorter-than-expected list is not meaningfully different Java-vs-Python
  behavior-wise (both would error), but a defensive min() avoids an unnecessary crash if any
  parameter is tuned later.
* **No Java tests for `dice` or `splitting`.** Section 7 — only the `walk` implementation has
  Java test coverage; the Python test-writer will need to design new tests for `dice`/`splitting`
  from first principles (reading the Java source directly, as this analysis did), with no existing
  Java assertions to port literally for those two scenarios.
