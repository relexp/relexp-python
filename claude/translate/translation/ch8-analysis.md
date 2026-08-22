# Chapter 8 Analysis (Java -> Python)

Analysis only. No Python or Java files were created or modified.

## 1. Chapter purpose

Chapter 8 implements a **continuing (non-episodic) average-reward
reinforcement-learning problem**: an EV/car parking lot that accepts or
rejects arriving vehicles to maximize long-run average fee income. Unlike
every prior chapter (2-7), there is no discounted-return / terminal-episode
structure -- the "episode" is a single long run artificially cut off at
`maxSteps`, and the state does not reset between "episodes" the way grid
chapters do.

The agent learns tabular state-action values with a **differential
(average-reward) update rule**: instead of bootstrapping toward a
discounted return, each step's TD target is
`(reward - runningAverageReward) + gamma * Q(s', a')`, where the next
action `a'` is chosen by the *same* epsilon-greedy behavior policy used to
act (on-policy) -- i.e. this is **differential semi-gradient Sarsa** for the
average-reward setting (Sutton & Barto section 10.3), not Q-learning,
despite the doc's more generic phrasing. A second, independently and more
slowly decaying learning rate tracks the running average-reward estimate
itself: `R_avg <- R_avg + lr_reward_avg(t) * tdError`, using the *same*
`tdError` just computed for the action-value update.

RL concepts demonstrated: the average-reward (differential) formulation of
control for continuing tasks; on-policy semi-gradient Sarsa with a
two-timescale update (fast learning rate for `Q(s,a)`, slow learning rate
for the running average-reward baseline); a tabular `HashMap`-based
value store keyed on a *reduced* state representation (occupancy count +
fee, deliberately excluding the step counter from `equals`/`hashCode` so
states reached at different step counts still share one memory slot); TD
error clipping via `tdMax`; and a decaying two-way exploration/learning-rate
schedule driven by the shared `LogarithmicDecay` class, same as several
earlier chapters.

`docs/chapter-08.md` is accurate and consistent with the source for
everything checked below, with one minor imprecision: it describes
`TrainerParking` generically ("updates the agent's memory") without
naming the algorithm as on-policy Sarsa-style bootstrapping (the next
action is chosen by the same exploratory policy, not greedily) -- worth
calling out explicitly in the Python docstrings since it is easy to
misread as Q-learning by analogy with chapter 4. No other
documentation/source disagreement was found.

## 2. Relevant Java files

### CHAPTER -- domain/environment/core

* `StateParking` (`StateParking.java`) -- wraps a `VariablesParking`
  (`nOccupied`, `fee`, `nSteps`). `ofStart(nOccup, fee)` sets
  `nSteps=ZERO_STEPS=0`; `of(nAvail, fee, nSteps)` is the general
  constructor. **`equals`/`hashCode` deliberately ignore `nSteps`**
  (delegates to `variables.equals(...)`, and its own `hashCode()` is
  `Objects.hash(nOccupied(), fee())`) -- two states with the same
  occupancy+fee but different step counts are the same map key. This is
  the mechanism that lets `AgentMemory`'s `HashMap<StateActionParking,
  Double>` collapse the (otherwise ever-growing, since `nSteps` increases
  every step) state space down to `nSpots+1` occupancy levels x 2 fee
  levels. Confirmed directly by
  `TestAgentMemory.noDuplicateStateActionObjectsInMemory` (section 7).
* `VariablesParking` (record) -- **has an internal inconsistency**: its
  own `equals()` ignores `nSteps` (`nOccupied == that.nOccupied && fee ==
  that.fee`) but its own `hashCode()` includes it
  (`Objects.hash(nOccupied, fee, nSteps)`) -- a textbook equals/hashCode
  contract violation *on this class itself*. It is harmless in practice
  only because nothing ever uses a bare `VariablesParking` as a hash key
  (`StateParking` is used instead, and *its* `hashCode()` correctly omits
  `nSteps`). Report as a documented Java inconsistency; the Python
  translation should implement `StateParking`'s equality/hash directly
  (e.g. a frozen dataclass with `eq`/`hash` based on `(n_occupied, fee)`
  only) and need not reproduce `VariablesParking`'s bug -- but flag it as
  a deliberate deviation, not a silent "fix" that goes unmentioned.
* `ActionParking` (enum) -- `ACCEPT`/`REJECT`, each with a display
  `symbol` (emoji, used only by `toString()`) and a `letter` ("A"/"R",
  used by tests and the heat-map plotter). `allActions()` = `[ACCEPT,
  REJECT]` (this order -- `ACCEPT` first, `.ordinal()==1`, `REJECT`
  `.ordinal()==0`, confirmed by `AgentMemoryFactory.getMockedValue`'s use
  of `a.ordinal()` and by `TestFeeEnum`'s analogous fee-ordinal checks).
  `random()` uses `RandUtil.getRandomIntNumber(0, 2)`.
* `FeeEnum` (enum) -- `NotCharging` (ordinal 0), `Charging` (ordinal 1).
  `feeValue(parameters)` returns `parameters.feeCharging()` if `Charging`,
  else `parameters.feeNoCharging()`. `random()` picks uniformly between
  the two.
* `EnvironmentParking` -- `step(state, action)`: an arrival occurs with
  probability `probArriving` (`parameters.isArriving()`); if arriving,
  parking is accepted iff a spot is free AND `action==ACCEPT`
  (`isArrivingAndParkingAccepted`); occupancy increases by 1 (clamped to
  `nSpots`) if accepted. Independently, a departure occurs with
  probability `probDeparting`; occupancy decreases by 1 (clamped to 0) if
  departing. **Both arrival and departure are evaluated every step,
  independently of each other and of whether the lot is full/empty** (not
  mutually exclusive). The fee for the *next* state is redrawn randomly
  only if a car is arriving this step (`isArriving ? FeeEnum.random() :
  state.fee()` -- i.e. the fee "sticks" at the current value on
  non-arrival steps, since there's nothing new to charge). `nSteps` always
  increments by 1. **Reward timing**: `getReward(state, isPark)` uses
  `state.fee()` -- the fee attached to the *state passed into* `step()`
  (i.e. the fee that was decided when the *current* customer arrived, at
  the *previous* step), not the newly-drawn fee for the *next* arrival --
  reward is `state.fee().feeValue(parameters)` if `isPark`, else `0`.
  `isTerminal` is computed from `parameters.isMaxStepsExceeded(state)`
  using the **state passed into `step()`** (the pre-transition state), not
  the resulting new state -- see section 6 for the resulting off-by-one
  loop-length implication.
* `NewStateResult` (record) -- `(state, isPark, isDeparting)`, an internal
  helper record used only inside `EnvironmentParking`.
* `StepReturnParking` (record, `@Builder`) -- `(stateNew, isPark,
  isDeparting, isTerminal, reward)`. `.empty()` builds an all-defaults
  instance (`stateNew=null`, booleans `false`, `reward=0.0`) used only as
  the trainer loop's pre-loop placeholder (immediately overwritten on the
  first iteration, `isTerminal()` starts `false` so the do-while always
  executes at least once).

### CHAPTER -- domain/environment/param

* `ParkingParameters` (record, `@Builder @With`) -- `nSpots`,
  `feeCharging`, `feeNoCharging`, `probArriving`, `probDeparting`,
  `probChargingRequest` (**declared but never read anywhere in the
  codebase** -- `isArriving`/`isDeparting`/reward/fee logic never
  references `probChargingRequest`; it is dead/vestigial data, confirmed
  by grep across all of `chapters.ch8`), `maxSteps`. `isArriving()` /
  `isDeparting()` sample `RandUtil.randomNumberBetweenZeroAndOne() <
  prob...`. `isMaxStepsExceeded(state)` = `state.nSteps() >= maxSteps()`.
  `nOccupAsInt(double)` = `Math.ceil(...)`, used only by the
  accept-advantage curve plotter to convert a `double` x-axis tick back to
  an occupancy count.

### CHAPTER -- domain/environment/startstate_supplier

* `StartStateSupplier` (enum) -- `DEFINED`, `ZEROOCCUP_RANDOMFEE`,
  `RANDOMOCCUP_RANDOMFEE`. `ofDefined(nOccup, fee)` builds a fixed-state
  supplier lambda (available for any member, though the name "DEFINED"
  suggests it's meant for that case specifically -- confirmed by
  `TestStartStateSupplierEnum.testOfDefined` calling it on `DEFINED`).
  `of(parkingParameters)`: for `RANDOMOCCUP_RANDOMFEE`, occupancy is
  uniform over `[0, nSpots]` inclusive (`getRandomIntNumber(0,
  nSpots+1)`) with a random fee; for `ZEROOCCUP_RANDOMFEE`, occupancy is
  always 0 with a random fee; **`DEFINED.of(...)` throws
  `IllegalArgumentException`** (must use `ofDefined` instead) -- confirmed
  by `TestStartStateSupplierEnum.testOf_InvalidEnum`.
* `StartStateSupplierI` (functional interface) -- `state()`.

### CHAPTER -- domain/agent/core

* `AgentParking` -- holds `agentParameters` and a mutable `memory`
  (settable, used by tests to inject a mocked memory).
  `chooseAction(s, probRandom)`: with probability `probRandom` returns
  `ActionParking.random()`, else `chooseActionNoExploration(s)` (argmax
  over `memory.readActionValues(s)`, via `Map.Entry` comparator --
  **ties broken by iteration order of a `HashMap<ActionParking,Double>`
  built from a `Collectors.toMap` over `ActionParking.allActions()`**, not
  a deterministic first/last-wins rule a Python port should assume
  matters; see section 10). `fitMemory(exp, learningRate)`: reads
  `Q(s', a')` (`exp.stateNew()`, `exp.actionNew()`), computes
  `qTar = exp.deltaReward() + gamma * Q(s',a')`, and calls
  `memory.fit(StateActionParking.ofExp(exp), qTar, learningRate)` -- note
  the value read for bootstrapping uses `(s', a')`, i.e. `a'` was already
  chosen *before* this call (on-policy Sarsa target, not a max over
  actions). Returns the *unclipped* `err0` (`valueTar - valOld`) --
  **the trainer uses this unclipped TD error, not the clipped one, to
  update the running average-reward estimate** (see section 6). `value(s)`
  = `Q(s, chooseActionNoExploration(s))`, used only by the heat-map value
  plotter.
* `ExperienceParking` (record, `@Builder`) --
  `(state, action, reward, stateNew, actionNew, rewardAverage, isPark,
  isDeparting, isTerminal)`. `deltaReward()` = `reward - rewardAverage`.
  `of(s, a, sr, actionNew, rewardAverage)` builds it from a step's
  `StepReturnParking` plus the externally-chosen `actionNew` and the
  running average-reward estimate *at the time the experience is built*
  (i.e. *before* this step's average-reward update is applied -- see
  section 6 for why this ordering matters).

### CHAPTER -- domain/agent/memory

* `AgentMemory` -- `Map<StateActionParking, Double>` (`HashMap`, default
  value `agentParameters.defaultValueStateAction()` for unseen keys, via
  `getOrDefault`). `readActionValues(s)` builds a fresh
  `Map<ActionParking, Double>` over *all* actions (`ActionParking.allActions()`)
  by reading each `(s, a)` (so both actions are always present, defaulted
  if unseen -- there is no partial/missing-action case). `value(s)` =
  `max` of `readActionValues(s).values()`. `fit(sa, valueTar,
  learningRate)`: `err0 = valueTar - read(sa)`;
  `clippedError = clip(err0, -tdMax, tdMax)`;
  `write(sa, valOld + learningRate*clippedError)`; **returns `err0`
  (unclipped)**, not the clipped/applied delta -- this return value is
  what flows through as `tdError` in `TrainerParking.train()` and is used
  both to report/log and, critically, to update the running average
  reward. `getNumberOfFittedStateActions()` = `mapValues.size()` (only
  counts keys that have been *written*, i.e. gone through `fit`/`write` at
  least once -- reads via `getOrDefault` never insert).
* `StateActionParking` (record) -- `(state, action)`, explicit
  `equals`/`hashCode` (delegating to `state`'s and `action`'s own
  equals/hashCode -- redundant given records already generate this, but
  harmless and just makes the delegation explicit).

### CHAPTER -- domain/agent/param

* `AgentParkingParameters` (record, `@Builder @With`) -- `tdMax`,
  `defaultValueStateAction`, `gamma`.

### CHAPTER -- domain/trainer/core

* `TrainerParking` -- `train()` is the chapter's central loop; see
  section 6 for the exact per-step sequence, which is the single most
  important thing to preserve. `logTimer()` -- CPU-timer log line, no
  Python equivalent needed (see section 4). Holds a `RecorderTrainerParking`
  it appends one `MeasuresParkingTraining` snapshot to, per step.
* `TrainerDependenciesParking` (record, `@Builder`) -- bundles `agent`,
  `environment`, `trainerParameters`, `startStateSupplier`, `timer`
  (`CpuTimer`), and three independently-configured `LogarithmicDecay`
  schedules: `probRandomDecay`, `learningRateRewardDecay`,
  `learningRateDecay`. Thin passthrough methods: `probRandom(step)`,
  `learningRateAvgReward(step)`, `learningRate(step)`, `chooseAction(...)`,
  `step(...)`, `updateAgentMemory(...)`.
* `TrainingStats` -- three running accumulators built each `train()` call:
  `rewardAccumulator` (`Accumulator`, plain running sum of raw per-step
  reward -- this is `RETURN`/`sumRewards`, a **cumulative sum over the
  entire run so far**, not a windowed/per-episode return, since the task
  is continuing), `rewardAverageAccumulator` (`Accumulator`, running sum
  of each step's `dar = lrRewardAvg(t) * tdError` increments -- since it
  starts at 0 and only ever accumulates these small increments, its
  running `.value()` *is* the current average-reward estimate `R_avg`,
  i.e. this is the incremental update `R_avg <- R_avg + increment` encoded
  as a running sum rather than an explicit reassignment), and
  `statsNofOccup` (Apache Commons `DescriptiveStatistics`, `.getMean()`
  used -- **the mean of every occupancy value added so far, over the
  entire run**, i.e. a genuinely cumulative/expanding-window mean, not a
  moving-window one).

### CHAPTER -- domain/trainer/param

* `TrainerParametersParking` (record, `@Builder @With`) --
  `learningRateActionValueStartEnd`, `learningRateRewardAverageStartEnd`,
  `probRandomActionStartEnd`, each an Apache Commons `Pair<Double,Double>`
  (start, end) fed into `LogarithmicDecay.of(pair, maxSteps)`.

### CHAPTER -- factory

* `ParkingParametersFactory` -- `forTest()`: `nSpots=5, feeCharging=2.0,
  feeNoCharging=1.0, probArriving=0.2, probDeparting=0.1,
  probChargingRequest=0.5, maxSteps=10`. `forRunning()`: `forTest()`
  `.withNSpots(5)` (no-op, already 5) `.withMaxSteps(100_000)
  .withFeeCharging(2.0).withFeeNoCharging(1).withProbArriving(1.0)
  .withProbDeparting(0.2)` -- i.e. `forRunning` is `forTest` with a much
  longer run, a car arriving every step (`probArriving=1.0`), and a higher
  departure rate.
* `AgentParkingParametersFactory` -- `forTest()`: `tdMax=1,
  defaultValueStateAction=0.0, gamma=0.99`. `forRunning()`: `forTest()`
  `.withTdMax(100.0).withGamma(1.0)` -- **`forRunning` uses `gamma=1.0`**,
  the undiscounted case that makes the average-reward update mathematically
  exact per Sutton & Barto's differential-Sarsa formula (see section 1);
  `forTest`'s `gamma=0.99` is a discounted variant used only by unit
  tests that don't depend on the exact differential-RL identity.
* `TrainerParametersFactory` -- constants `PROB_RAND_ACTION=0.3,
  LR_AV=0.01, LR_AVGREWARD_START=0.01, LR_AVGREWARD_END=0.001`.
  `forRunning()`: `learningRateActionValueStartEnd=(0.01, 0.01)`
  (**constant, not decaying** -- start equals end), `learningRateRewardAverageStartEnd=(0.01,
  0.001)` (**decays 10x**, i.e. the average-reward learning rate slows
  down over training while the action-value learning rate stays flat --
  this is the "two-timescale" structure typical of average-reward control:
  a *slower*-adapting reward-rate estimate), `probRandomActionStartEnd=(0.3,
  0.3)` (**also constant** -- exploration probability does *not* decay in
  this chapter, unlike chapters 4/6/7's typical decaying-exploration
  pattern). **No `forTest()` method exists on this factory** -- test files
  that need trainer parameters call `forRunning()` directly (confirmed:
  `TestCorrectPolicyWhenTrained` uses `TrainerParametersFactory.forRunning()`
  even though it also uses `ParkingParametersFactory.forRunning()` /
  `AgentParkingParametersFactory.forRunning()` for a full-scale train --
  there is no lightweight trainer-parameter variant in this chapter at
  all).
* `TrainerDepFactory` -- `getTrainerDependenciesParking(agentPar, envPar,
  tp, startSup)`: builds `AgentParking.of(agentPar)`,
  `EnvironmentParking.of(envPar)`, `CpuTimer.empty()`, and the three
  `LogarithmicDecay` schedules, **all three built with `timeEnd =
  envPar.maxSteps()`** (i.e. all three schedules span the same horizon as
  the environment's step cutoff, not an independently-configurable
  horizon).
* `AgentMemoryFactory` -- `fillMemory(parameters, counter, agentMemory)`:
  for every `(action, fee, nOccup in [0, nSpots])` triple (**note the
  loop's inclusive `nOcc <= parameters.nSpots()`**, i.e. `nSpots+1`
  occupancy levels, matching `RANDOMOCCUP_RANDOMFEE`'s inclusive range),
  writes `getMockedValue(...)` and increments `counter`.
  `getMockedValue(s, a, parameters) = s.fee().feeValue(parameters) *
  s.nOccupied() + a.ordinal()` (a synthetic, strictly-increasing-in-fee
  test fixture value -- **not a real learned value**, used only to build
  deterministic mock memories for `TestAgentMemory`/`TestAgentParking`).
  `createMock(parameters)` builds a full `AgentMemory` this way using
  `AgentParkingParametersFactory.forTest()`.

### CHAPTER -- plotting

* `RecorderTrainerParking` -- `List<MeasuresParkingTraining>`;
  `add`, `isEmpty`, `trajectory(measureEnum)` (maps the list through the
  enum's `mapFunction`).
* `MeasuresParkingTraining` (record, `@Builder`) -- `(step, sumRewards,
  rewardAverage, nOoccupAvg)` -- **note this is a chapter-8-local
  snapshot type, structurally different from and unrelated to
  `core.plotting_rl.progress_plotting.ProgressMeasures`** (which has
  `sum_rewards`/`n_steps`/`td_error`/... but no `reward_average` or
  `n_occup_avg` field) -- ch8 cannot reuse the existing core
  `ProgressMeasures`/`RecorderProgressMeasures`/`ProgressMeasureEnum`
  trio and needs its own chapter-scoped equivalents (mirroring how the
  Java chapter keeps its own `plotting` package rather than putting these
  types in `core`).
* `MeasuresParkingTrainingEnum` -- `EPISODE` ("Episode", maps
  `pm.step()` -- **named "EPISODE" but is actually the step index**,
  a naming leftover from the episodic-chapter pattern that doesn't quite
  fit this continuing task; not otherwise used by any plotter in this
  chapter, since `ErrorBandPlotterParking.X_LABEL` hardcodes `"Step"`
  instead of using this description), `RETURN` ("Return", `pm.sumRewards()`),
  `REWARD_AVG` ("Average reward", `pm.rewardAverage()`), `NOCCUP_AVG`
  ("Average n. occup", `pm.nOoccupAvg()`).
* `TrainerPlotter` -- `plotTrainEvolution(path, trainer)`: plots
  `REWARD_AVG` and `NOCCUP_AVG` (**not `RETURN`/`EPISODE`** -- those two
  enum members exist but are never plotted by the runner) via
  `ErrorBandPlotterParking.ofFiltering(recorder, path,
  "parking_training_rAvg_", N_WINDOWS_FILTERING=10)`. **Both calls reuse
  the same `fileName="parking_training_rAvg_"` prefix** (the actual enum
  name is appended inside `ErrorBandPlotterParking.showAndSavePlot`, so
  the two output files still get distinct names, but the shared literal
  looks like it should probably have been parameterized per-measure --
  likely a minor Java naming slip, not a behavioral bug, since the final
  filenames do differ).
* `ErrorBandPlotterParking` -- `plotAndSave(measures)`: for each measure,
  builds `ErrorBandData.of(recorder.trajectory(measure), nWindows)` and
  plots it. **The filtering algorithm is a sliding-window moving average
  (`core.foundation.gadget.math.MovingAverage`, window length =
  `series.length / nWindows`), not the bucketed-mean/std windowing used
  by chapters 4/6/7's `plot_progress_measure`/`plot_error_band`.** The
  "error" band is `abs(movingAverage(y) - y)`, itself smoothed with a
  *second* moving-average pass (same window length) -- i.e. it's a
  smoothed-signal-vs-smoothed-absolute-deviation band, not a mean+/-std
  band over sub-windows. `xData` = `0, 1, ..., length-1` (one point per
  *original* data point, i.e. per step -- not one point per window, since
  the moving average preserves the input length). `X_LABEL = "Step"`
  (hardcoded, not derived from `MeasuresParkingTrainingEnum.EPISODE`'s
  description). This is chapter-8-specific plotting logic with **no
  existing Python core equivalent** -- see section 9.
* `AgentParkingMemoryHeatMapPlotter` -- two heat maps (`plotMemory`):
  "actions" (letter per cell) and "values" (rounded `agent.value(s)` per
  cell), each a `nRows=2` (fee levels) x `nCols=nSpots` (occupancy 0 to
  `nSpots-1` -- **note: `nCols=parameters.nSpots()`, and the loop is `for
  nOccup in [0, nCols)`, i.e. `nSpots` values, `0..nSpots-1` -- this
  *excludes* the fully-occupied `nOccup==nSpots` cell**, unlike
  `AgentMemoryFactory.fillMemory`'s inclusive `0..nSpots` range used to
  build test fixtures; a Python port should preserve this asymmetry
  exactly, it is not an oversight to "fix"). Y-axis = fee (`FeeEnum.allFees()`
  order: `NotCharging` row 0, `Charging` row 1); x-axis = occupancy count.
  Cell text: action letter ("A"/"R") or `value` rounded to 1 digit.
* `AgentParkingMemoryCurvePlotter` -- the "accept advantage" curve:
  x-axis = occupancy (`0..nSpots-1`, via `ListCreatorUtil.createFromZeroToNofItems(nSpots)`
  -- same `nSpots`-exclusive-of-full-lot range as the heat map), y-axis =
  `Q(s,ACCEPT) - Q(s,REJECT)` read directly from
  `dependencies.agent().getMemory()` (bypassing `chooseAction`/exploration
  entirely -- a pure memory readout), one line per `FeeEnum` (two lines:
  `NotCharging`, `Charging`). Legend is explicitly **disabled**
  (`withShowLegend(false)`) despite two series being plotted -- series are
  distinguished only by line color (`Color.BLACK`, `Color.GRAY`, in
  `FeeEnum.allFees()` order) and, in the Java output file name, by the
  runner's `FEE_CHARGING` suffix -- **a Python port should add a legend**
  (or at least labeled lines) since matplotlib defaults differ from
  XChart and an unlabeled two-color line chart is materially less
  readable without book-page context; flag as a deliberate improvement,
  not a silent behavior change, since `CLAUDE.md` says preserve "meaning
  of plots" not pixel-for-pixel Java chart settings.

### RUNNER -- `src/run/java/ch8` (1 file, see section 3)

### TEST -- `src/test/java/chapters/ch8` (7 files, see section 7)

## 3. Runnable examples

* **`RunnerTrainerParking`** (`src/run/java/ch8/RunnerTrainerParking.java`)
  -- the sole runnable example. `FEE_CHARGING=2` (comment: "2 or 3" --
  the two values `TestCorrectPolicyWhenTrained` exercises).
  Builds parameters: `ParkingParametersFactory.forRunning().withFeeCharging(FEE_CHARGING)`,
  `TrainerParametersFactory.forRunning()`, `AgentParkingParametersFactory.forRunning()`,
  start-state supplier `StartStateSupplier.ZEROOCCUP_RANDOMFEE.of(envPar)`.
  Builds dependencies via `TrainerDepFactory.getTrainerDependenciesParking(...)`,
  trains via `TrainerParking.of(dependencies).train()`, logs elapsed time,
  then produces three outputs:
  1. `TrainerPlotter.plotTrainEvolution(path, trainer)` -- `REWARD_AVG` and
     `NOCCUP_AVG` filtered curves vs. step.
  2. `AgentParkingMemoryHeatMapPlotter.of(dependencies, path,
     plotCfg).plotMemory(Pair.create(feeNoCharging, FEE_CHARGING))` --
     action and value heat maps (fee x occupancy).
  3. `AgentParkingMemoryCurvePlotter.of(dependencies).saveAndShow(path,
     "park_values_curve_fee" + FEE_CHARGING, plotCfg)` -- accept-advantage
     vs. occupancy, one line per fee.

  All outputs write under `ConfigFactory.pathPicsConfig().ch8()`.

## 4. Required core dependencies

### Already translated in `src/core/` -- reuse directly, no changes needed

* `src/core/gadget/math/logarithmic_decay.py` (`LogarithmicDecay`,
  `.calc_out(time)`) -- exactly what `probRandomDecay` /
  `learningRateDecay` / `learningRateRewardDecay` need; note its
  `calc_out` enforces `0 <= time <= time_end` just like Java's `calcOut` --
  confirm the trainer never calls it with `time == maxSteps` exactly (it
  doesn't: `t = s.nSteps()` is read *before* the step that would push it
  to `maxSteps`, and the loop terminates on the step where the pre-step
  state's `nSteps >= maxSteps`, so `t` passed to the three decay schedules
  never exceeds `maxSteps - 1`; see section 6 for the exact boundary).
* `src/core/util/math_util.py` (`clip(value, min_value, max_value)`) --
  exactly what `AgentMemory.fit`'s TD-error clipping needs
  (`MathUtil.clip` -> `clip`).
* `src/core/gadget/cond/counter.py` (`Counter`, `.increase()`, `.count`)
  -- used only by `AgentMemoryFactory.fill_memory`'s test-fixture helper.
* `src/core/gadget/math/moving_average.py` (`MovingAverage`,
  `length_window`, `.get_filtered()`) -- **already an exact match** for
  Java's `core.foundation.gadget.math.MovingAverage`, and is precisely the
  primitive `ErrorBandPlotterParking`'s filtering (`ErrorBandData.filter`)
  is built on. No new core math helper is needed for this -- only the
  chapter-specific `ErrorBandData`/`ErrorBandPlotterParking` wrapper logic
  around it is missing (see section 9).
* `src/core/plotting_rl/error_band_plotter.py` (`plot_error_band`) --
  **not applicable here** despite the similar name: it implements
  mean+/-std bands over an explicit swept x-axis (chapters 6/7's
  hyperparameter-sweep use case), a different algorithm from
  `ErrorBandPlotterParking`'s moving-average smoothing. Do not reuse it
  for ch8's training-progress plots; a new function is needed (section 9).

### Missing -- must be added, and correctly scoped

* **`core.foundation.gadget.timer.CpuTimer`** -- used only for a
  human-readable elapsed-time log line
  (`dependencies.timer().timeInSecondsAsString()` in
  `RunnerTrainerParking`/`TrainerParking.logTimer()`). Per prior chapters'
  precedent (timers are logging/diagnostic, not RL-behavioral), do not
  port a `CpuTimer` class -- use Python's `time.perf_counter()` inline in
  the ch8 runner if elapsed-time reporting is wanted at all; this is not a
  core dependency worth adding.
* **`core.foundation.gadget.math.Accumulator`** -- a two-line running-sum
  wrapper (`add`, `value`, `reset`). No Python equivalent exists yet and
  it is trivial; either add a minimal `src/core/gadget/math/accumulator.py`
  (if judged generically reusable -- it has no chapter-specific content,
  similar to `MovingAverage`/`Counter`) or just use a plain `float`
  accumulator variable inside `TrainingStats`'s Python port -- a judgment
  call for the converter, but note that `TrainingStats` itself
  (reward-sum + average-reward-running-estimate + cumulative-occupancy-mean
  bundle) is chapter-specific and belongs under `chapters/ch8/`, not
  `core/`, regardless of whether its `Accumulator` primitive is promoted.
* Apache Commons `DescriptiveStatistics.getMean()` (used by
  `TrainingStats.statsNofOccup`) -- only `.getMean()` is actually called;
  a plain running-sum/running-count pair (`sum / count`, updated each
  step) reproduces the exact required behavior (cumulative mean over the
  whole run so far) without needing a general statistics library
  dependency.

### Missing -- new chapter-8-local domain/factory/plotting code (per
`docs/chapter-08.md`'s own framing of `chapters.ch8.domain`/`factory`/
`plotting` as chapter-owned; also explicitly noted in the doc: "Chapter
8's own domain code ... is not reused by other chapters ... it does not
build on `core.gridrl`")

* `StateParking`, `VariablesParking`, `ActionParking`, `FeeEnum`,
  `NewStateResult`, `StepReturnParking`, `EnvironmentParking`,
  `ParkingParameters` (`chapters/ch8/domain/environment/`) -- new; no
  `core.gridrl` reuse applies (parking state is not a grid position).
* `StartStateSupplier`, `StartStateSupplierI`
  (`chapters/ch8/domain/environment/startstate_supplier/`) -- new; in
  idiomatic Python this is naturally a small set of factory functions or
  an `Enum` with a `.supplier(params)` method returning a `Callable[[],
  StateParking]`, rather than a Java-style functional-interface enum --
  per `CLAUDE.md`'s "avoid unnecessary ... interfaces", a plain
  `Callable[[], StateParking]` type alias is likely preferable to a
  dedicated `StartStateSupplierI` protocol/class for something this small.
* `AgentParking`, `ExperienceParking`, `AgentMemory`, `StateActionParking`,
  `AgentParkingParameters` (`chapters/ch8/domain/agent/`) -- new.
* `TrainerParking`, `TrainerDependenciesParking`, `TrainingStats`,
  `TrainerParametersParking` (`chapters/ch8/domain/trainer/`) -- new; no
  core equivalent exists or should exist (`core.gridrl.trainer_grid_*`
  is built around episodic grid trainers and does not fit this continuing,
  non-grid, average-reward task).
* `ParkingParametersFactory`, `AgentParkingParametersFactory`,
  `TrainerParametersFactory`, `TrainerDepFactory`, `AgentMemoryFactory`
  (`chapters/ch8/factory/`) -- new, thin factory functions mirroring
  `chapters/ch4/implem/treasure/factory/`'s style.
* `RecorderTrainerParking`, `MeasuresParkingTraining`,
  `MeasuresParkingTrainingEnum`, `TrainerPlotter`, `ErrorBandPlotterParking`,
  `AgentParkingMemoryHeatMapPlotter`, `AgentParkingMemoryCurvePlotter`
  (`chapters/ch8/plotting/`) -- new; **cannot** be built on
  `core.plotting_rl.progress_plotting.ProgressMeasures`/
  `RecorderProgressMeasures`/`ProgressMeasureEnum` (field mismatch, see
  section 2) or on `chapters/ch4/plotting/progress_measures_plotter.py`
  (different, bucketed-mean/std filtering algorithm) -- needs its own
  moving-average-based error-band plot function built on the existing
  `core/gadget/math/moving_average.py`.

### Not needed (Java-only, no Python equivalent required)

* `core.foundation.config.ConfigFactory`/`PathAndFile`/`PlotConfig` --
  Java output-path/plot-sizing resolution; per ch2-ch7 precedent, Python
  plotting functions return `Axes`/`Figure` objects and the runner
  optionally calls `plt.savefig(...)`/`plt.show()`.
* `core.plotting_core` (`ChartSaver`, `ManyLinesChartCreator`,
  `HeatMapWithStringTextInCellsCreator`) and
  `core.plotting_rl.chart.StringTextChartFactory`,
  `core.plotting_rl.progress_plotting.ErrorBandSaverAndPlotter` -- XChart/
  JFreeChart ceremony; translate to matplotlib per `CLAUDE.md`, following
  `chapters/ch4/plotting/grid_agent_plotter.py`'s existing text-annotated-
  grid pattern for the heat maps (`ax.text(...)` per cell) and a plain
  `ax.plot`/`fill_between` pair for the curve and error-band plots.
* `core.foundation.util.rand.RandUtil` -- replace with plain
  `random.random()`/`random.choice(...)`, matching the existing idiom
  already used throughout the translated chapters.
* `com.google.common.base.Preconditions` -- replace with plain `if`/
  `raise ValueError(...)`, as elsewhere in the translated codebase.
* Lombok annotations (`@Builder`, `@With`, `@Getter`, `@AllArgsConstructor`,
  etc.) -- replaced by idiomatic Python dataclasses/plain classes per
  `CLAUDE.md`.

## 5. Architecture / dependency flow

```
run (RunnerTrainerParking, run/ch8)
  -> factory (ParkingParametersFactory / AgentParkingParametersFactory / TrainerParametersFactory)
  -> factory (StartStateSupplier.ZEROOCCUP_RANDOMFEE.of(envPar))
  -> factory.TrainerDepFactory                              -- builds AgentParking + EnvironmentParking + 3x LogarithmicDecay(timeEnd=maxSteps)
  -> domain.trainer.TrainerParking.train()                   -- single continuing run, do-while over steps (see section 6)
    -> domain.environment.EnvironmentParking.step(s, a)      -- arrival/departure/fee/reward model
    -> domain.agent.AgentParking.choose_action / fit_memory  -- epsilon-greedy behavior policy + differential-Sarsa TD update
    -> domain.trainer.TrainingStats                          -- running reward sum, running average-reward estimate, cumulative occupancy mean
    -> plotting.RecorderTrainerParking                       -- appends one MeasuresParkingTraining per step
  -> plotting (TrainerPlotter, AgentParkingMemoryHeatMapPlotter, AgentParkingMemoryCurvePlotter)
    -> plotting.ErrorBandPlotterParking -> core.gadget.math.MovingAverage
```

Unlike every prior grid-based chapter, chapter 8 does **not** route through
`core.gridrl` at any layer -- state, action, environment, agent, memory,
and trainer are all chapter-local types built from scratch around the
occupancy+fee state representation.

## 6. Behavior that must be preserved

**The exact per-step sequence inside `TrainerParking.train()`** -- the
chapter's core mechanism:

```
s = start_state_supplier.state()
a = agent.choose_action(s, prob_random(s.n_steps))     # initial action, n_steps==0
stats = TrainingStats.empty()
sr = StepReturnParking.empty()                          # placeholder; is_terminal() starts False
do:
    t = s.n_steps                       # step count of the PRE-transition state
    prob_random = decay_prob_random(t)
    lr = decay_learning_rate(t)
    sr = environment.step(s, a)
    state_new = sr.state_new
    a_new = agent.choose_action(state_new, prob_random)   # SAME prob_random(t) used to pick the on-policy next action
    exp = ExperienceParking.of(s, a, sr, a_new, stats.reward_average())
    #      ^ rewardAverage passed here is the estimate BEFORE this step's update
    td_error = agent.fit_memory(exp, lr)   # UNCLIPPED (valueTar - valueOld); this is what's returned, not the clipped delta actually applied
    s = state_new                        # (Java calls .copy(); Python does not need to, states are effectively immutable)
    a = a_new
    dar = learning_rate_avg_reward(t) * td_error   # SAME t, SAME td_error just computed for the action-value fit
    stats.update(sr.reward, dar, s.n_occupied)      # reward_average_accumulator += dar  =>  running R_avg <- R_avg + dar
    recorder.add(MeasuresParkingTraining(step=s.n_steps, sum_rewards=stats.reward_sum(),
                                          reward_average=stats.reward_average(),   # AFTER this step's update
                                          n_occup_avg=stats.mean_n_occup()))
while not sr.is_terminal
```

Five points a Python port must get exactly right (each independently easy
to get backwards):

1. **The next action `a'` is chosen with the *same* `prob_random(t)`
   computed for the *current* step `t`**, using the *new* state -- not a
   freshly-recomputed `prob_random(t+1)`. This is what makes the algorithm
   on-policy Sarsa-style (the actually-executed next action is also the
   action bootstrapped toward).
2. **`ExperienceParking.reward_average` is the running average *before*
   this step's update** -- `stats.reward_average()` is read to build `exp`
   *before* `agent.fit_memory` is called and *before* `stats.update(...)`
   applies this step's `dar` increment. The recorded
   `MeasuresParkingTraining.reward_average`, by contrast, is read *after*
   `stats.update(...)` -- i.e. the TD target for this step uses the
   *previous* step's average-reward estimate, but the plotted/logged curve
   shows the estimate already including this step's own contribution.
   Getting this ordering backwards (e.g. updating `stats` before building
   `exp`) would silently change the differential-RL update's meaning.
3. **`fit_memory` returns the unclipped `err0 = valueTar - valueOld`**,
   and it is this unclipped value -- not the clipped delta actually added
   to `Q(s,a)` -- that feeds `dar = lr_reward_avg(t) * td_error` and
   therefore the running average-reward update. `tdMax` clipping affects
   only the action-value write, never the average-reward estimate.
4. **Loop termination uses the pre-transition state's `n_steps`**
   (`parameters.is_max_steps_exceeded(state)` inside `environment.step`,
   called with the state passed *into* `step`, i.e. before `n_steps` is
   incremented for this step). Concretely: the step where the *incoming*
   state already has `n_steps >= max_steps` is the terminal one, and it
   still executes fully (environment steps, memory updates, recorder
   records) before the loop exits -- so the run performs `max_steps + 1`
   total steps, not `max_steps`. A Python port should replicate this
   off-by-one exactly (e.g. `while state.n_steps < max_steps: ...` checked
   on the state *before* stepping, with the loop body always running once
   even on `max_steps == 0`, matching Java's do-while).
5. **Reward uses the fee attached to the pre-transition state**
   (`state.fee()`, decided when that customer arrived), not the newly
   redrawn fee for whichever customer arrives next -- `EnvironmentParking.step`'s
   own comment ("The fee used here was calculated earlier, at the step a
   vehicle arrived") documents this explicitly; preserve it.

**The differential (average-reward) TD target**:
`q_target = (reward - reward_average) + gamma * Q(state_new, action_new)`,
fit via `Q(s,a) <- Q(s,a) + learning_rate * clip(q_target - Q(s,a), -td_max, td_max)`.
With `forRunning()`'s `gamma=1.0`, this is the textbook differential
semi-gradient Sarsa update; `forTest()`'s `gamma=0.99` is a discounted
variant used only by fast unit tests.

**State equality/hash intentionally ignores step count** -- `StateParking`
(and the memory keyed on `StateActionParking(state, action)`) treats two
states with equal `(n_occupied, fee)` but different `n_steps` as the same
key. This is essential for the tabular memory to stay small
(`nSpots+1` occupancy levels x 2 fees x 2 actions, confirmed by
`TestAgentMemory.correctHashing_thenCorrectNofItemsMemory`/
`noDuplicateStateActionObjectsInMemory`) despite `n_steps` monotonically
increasing every step of a 100,000-step run. A Python `StateParking`
dataclass must define `__eq__`/`__hash__` on `(n_occupied, fee)` only
(e.g. `@dataclass(frozen=True)` with `n_steps` excluded via
`field(compare=False)`), not on all three fields.

**Both action-value and average-reward learning rates, plus exploration
probability, are all keyed off the *same* step index `t`** and all three
`LogarithmicDecay` schedules share `time_end = env_params.max_steps` --
there is no separate horizon parameter for exploration vs. learning rates.

**`forRunning()`'s exploration probability and action-value learning rate
are both non-decaying constants** (`(0.3, 0.3)` and `(0.01, 0.01)`
respectively) -- only the average-reward learning rate actually decays
(`(0.01, 0.001)`). Do not assume decay is meaningful for all three
schedules just because `LogarithmicDecay` is used uniformly to build them.

## 7. Existing Java tests

* `TestStateParking.java` -- `of_start`/`of` construction, `nSteps==0` for
  `ofStart`, `toString()` format (delegates to `VariablesParking`'s, which
  omits `nSteps` -- e.g. `"VariablesParking[nOccupied=10, fee=NotCharging]"`
  even when constructed with `nSteps=3`), `ZERO_STEPS==0` constant.
* `TestFeeEnum.java` -- `feeValue` returns the correct parameter for each
  member; ordinals pinned (`NotCharging==0`, `Charging==1`).
* `TestStartStateSupplierEnum.java` -- `ofDefined` round-trips exact
  occupancy/fee; `RANDOMOCCUP_RANDOMFEE` occupancy in `[0, nSpots]`
  inclusive; `ZEROOCCUP_RANDOMFEE` occupancy always 0; `DEFINED.of(...)`
  throws `IllegalArgumentException`.
* `TestEnvironmentParking.java` -- accept/reject single-step reward and
  occupancy sanity checks (`possibleRewards` membership rather than exact
  values, since arrival/departure are stochastic); `n_steps` increments by
  exactly 1 per step; a full-lot accept step never increases occupancy
  above `nSpots` (`isPark==False` when full); three "step many times"
  tests confirm occupancy can go up, down, or stay the same from
  mid-range, zero, and full starting occupancy respectively (each a
  100-iteration stochastic membership test over the *set* of observed
  occupancy values -- port with the same iteration count as a legitimate
  flaky-but-reliable stochastic test); a low-departure-probability
  (`probDeparting=0.01`) 100-step run confirms the lot ends up at or near
  full occupancy when accepting every offered car.
* `TestAgentMemory.java` -- `read_action_values` returns both actions;
  `value` on an empty memory equals `default_value_state_action`; `fit`
  changes both the returned error and the stored value away from 0 (given
  a nonzero `value_tar`); `write`/`read` round-trip exactly; reading an
  unknown state-action returns the default (`0.0`); a hashing test fills
  memory via `AgentMemoryFactory.fillMemory` and confirms
  `counter.count == memory.getNumberOfFittedStateActions()` (i.e. every
  fixture write actually lands as a distinct map key) plus, separately, a
  100-iteration random-state read-back test confirming every read exactly
  matches `AgentMemoryFactory.getMockedValue(...)`. **The most important
  test is `noDuplicateStateActionObjectsInMemory`** (explicitly commented
  "Tricky one" in the Java source): writing to `(s1, a)` and then to
  `(s2, a)`, where `s2` has the same occupancy+fee as `s1` but a different
  `n_steps`, must leave exactly **one** entry in the memory (the second
  write overwrites the first's slot) -- this is the direct behavioral
  proof of point 2 in section 2/6 (state equality ignoring step count) and
  must be ported with an equivalent assertion.
* `TestAgentParking.java` -- `choose_action` with `prob_random=0.5`
  returns a valid action (doesn't assert *which*, since it's stochastic);
  `choose_action_no_exploration` against a mocked memory (`AgentMemoryFactory.createMock`,
  where `ACCEPT` always has ordinal 1 > `REJECT`'s 0 added to the same
  base fee-scaled value, so `ACCEPT` always wins) returns `ACCEPT` for
  *any* random state; `fit_memory` on a fresh experience with
  `reward=10, reward_average=0` leaves `Q(state, action) > 0` afterward.
* `TestCorrectPolicyWhenTrained.java` -- **the chapter's key regression
  test**: trains two full `forRunning()`-scale agents (100,000 steps
  each) at `fee_charging=2` and `fee_charging=3` respectively (both using
  `AgentParkingParametersFactory.forRunning()`/`TrainerParametersFactory.forRunning()`/
  `ParkingParametersFactory.forRunning()` and a `ZEROOCCUP_RANDOMFEE`
  start), then asserts the **learned greedy policy** (`choose_action_no_exploration(...).letter`)
  matches an exact expected table per `(n_occupied, fee)`: at
  `fee_charging=2`, only `(4, NotCharging)` is rejected (all other
  combinations up to occupancy 4 accept, including *all* charging-fee
  states); at `fee_charging=3`, both `(3, NotCharging)` and
  `(4, NotCharging)` are rejected, while charging-fee states still always
  accept. This encodes the economically-sensible learned behavior (reject
  low/no-fee customers when the lot is nearly full, but always accept
  when a higher fee is being charged) as a concrete, checkable outcome --
  port faithfully as a slow/full-scale regression test (not a fast unit
  test), and do not shrink `max_steps` merely for speed, per `CLAUDE.md`'s
  guidance (echoing chapter 7's precedent) that only *smoke* tests should
  use small workloads, not tests whose assertions are tuned to a specific
  full-scale training outcome.

## 8. Plotting behavior

**`REWARD_AVG` / `NOCCUP_AVG` training-progress curves**
(`TrainerPlotter.plot_train_evolution`) -- x-axis = training step
(`"Step"`, one point per step, `0..max_steps`); y-axis = the running
average-reward estimate / the cumulative mean occupancy, respectively,
smoothed with a moving average (window length = `series_length /
n_windows`, `n_windows=10`) rather than the bucketed mean/std used
elsewhere in the codebase. The "error band" around each smoothed line is
`abs(moving_average(y) - y)`, itself further smoothed with a second
moving-average pass of the same window length -- so the band width
reflects local volatility of the raw signal around its own smoothed
trend, not a statistical std across repeated runs. **`RETURN` (cumulative
reward sum) and `EPISODE`/step-index are never actually plotted by the
runner**, despite `MeasuresParkingTrainingEnum` defining them -- a Python
port's runner should match this (plot only reward-average and mean-
occupancy) unless the user wants the extra curves for debugging.

**Action / value heat maps** (`AgentParkingMemoryHeatMapPlotter.plot_memory`)
-- two separate heat maps, each with **fee on the y-axis** (2 rows:
`NotCharging`, `Charging`) and **occupancy count on the x-axis**
(`nSpots` columns, `0..nSpots-1` -- excludes the fully-occupied cell,
see section 2). Cell text is the greedy action letter ("A"/"R") in the
"actions" map, or the rounded (1 decimal) learned value
`agent.value(state)` in the "values" map. This is the chapter's primary
visual proof of the learned policy, directly comparable to
`TestCorrectPolicyWhenTrained`'s expected-action table.

**Accept-advantage curve** (`AgentParkingMemoryCurvePlotter.get_chart`)
-- x-axis = occupancy count (`0..nSpots-1`); y-axis = "Accept advantage"
= `Q(state, ACCEPT) - Q(state, REJECT)`, read directly from the trained
agent's memory (bypassing the policy/exploration layer); **two series**,
one per fee level (`NotCharging`, `Charging`), read straight from memory
rather than recomputed via any smoothing. A positive value means
accepting is preferred at that occupancy/fee; the curve should cross zero
near the occupancy level where `TestCorrectPolicyWhenTrained` shows the
policy switches from accept to reject. The Java chart disables its
legend (distinguishing series only by color) -- recommend adding a
legend/labels in the Python port for clarity, flagged as a deliberate,
documented deviation (see section 2).

All three plot outputs are chapter-scoped (`chapters/ch8/plotting/`);
none depend on `core.gridrl`-oriented plotting helpers
(`grid_agent_plotter.py`, `grid_environment_plotter.py`) since the parking
state is not a grid position.

## 9. Suggested Python files

New chapter-8 files (mirroring the Java package split and existing
ch4/ch6/ch7 precedent for module layout):

```
src/chapters/ch8/
  domain/
    environment/
      state_parking.py            # StateParking (eq/hash on (n_occupied, fee) only, see section 6)
      action_parking.py           # ActionParking enum
      fee_enum.py                 # FeeEnum
      step_return_parking.py      # StepReturnParking (+ internal new-state-result helper, or inline)
      environment_parking.py      # EnvironmentParking
      parking_parameters.py       # ParkingParameters
      start_state_supplier.py     # StartStateSupplier-equivalent (functions or small Enum)
    agent/
      agent_parking.py            # AgentParking
      experience_parking.py       # ExperienceParking
      agent_memory.py             # AgentMemory
      state_action_parking.py     # StateActionParking
      agent_parking_parameters.py # AgentParkingParameters
    trainer/
      trainer_parking.py          # TrainerParking (the core train() loop, section 6)
      trainer_dependencies_parking.py
      training_stats.py           # TrainingStats (running sum/avg/mean bundle)
      trainer_parameters_parking.py
  factory/
    parking_parameters_factory.py
    agent_parking_parameters_factory.py
    trainer_parameters_factory.py
    trainer_dep_factory.py
    agent_memory_factory.py       # test-fixture builder
  plotting/
    recorder_trainer_parking.py   # + measures_parking_training.py, measures_parking_training_enum.py
    error_band_plotter_parking.py # moving-average-based band, built on src/core/gadget/math/moving_average.py
    agent_parking_memory_heat_map_plotter.py
    agent_parking_memory_curve_plotter.py

run/ch8/
  runner_trainer_parking.py

tests/chapters/ch8/
  test_state_parking.py
  test_fee_enum.py
  test_start_state_supplier.py
  test_environment_parking.py
  test_agent_memory.py
  test_agent_parking.py
  test_correct_policy_when_trained.py   # slow/full-scale, per section 7
  test_runner_smoke.py                  # per ch4/ch7 precedent, small max_steps
```

Possible new core file (judgment call, see section 4):

```
src/core/gadget/math/accumulator.py     # optional; trivial enough that
                                         # TrainingStats could equally just
                                         # use plain float fields
```

## 10. Risks and ambiguities

* **Argmax tie-breaking in `choose_action_no_exploration`** -- Java's
  `memory.readActionValues(s).entrySet().stream().max(Comparator.comparingDouble(...))`
  iterates a `HashMap<ActionParking, Double>` whose entry order is JVM-
  hashmap-dependent (though with only 2 enum keys it is likely stable in
  practice per-JVM-run). In the current data, ties only matter for
  never-visited states, where both actions default to
  `defaultValueStateAction` (`0.0` for both `forTest()` and `forRunning()`)
  -- an exact tie. No Java test currently pins down *which* action wins a
  tie (`TestAgentParking.testChooseActionNoExploration` uses mocked data
  where `ACCEPT` always strictly wins). A Python port using, e.g.,
  `max(actions, key=lambda a: values[a])` over `[ACCEPT, REJECT]` in that
  order will deterministically prefer `ACCEPT` on ties -- reasonable and
  arguably *more* deterministic than the Java original, but flag this as
  a behavior that was technically unspecified in Java and is now pinned
  by construction in Python; note it in the ported code's docstring
  rather than silently matching-by-accident.
* **`VariablesParking`'s internal equals/hashCode inconsistency** (section
  2) -- confirmed a genuine Java bug (violates the equals/hashCode
  contract on `VariablesParking` itself), but harmless in practice because
  only `StateParking` (whose own hashCode is independently, correctly
  derived) is ever used as a map key. Python should implement `StateParking`
  directly with consistent `(n_occupied, fee)`-only equality/hash and
  should not attempt to reproduce `VariablesParking` as a literal
  intermediate wrapper with the same bug -- report the Java inconsistency
  per the `java-analyzer` mandate, but the fix is simply "don't carry the
  bug forward," not a design question.
* **`probChargingRequest` is dead data** -- present in `ParkingParameters`
  and every factory (`forTest`/`forRunning`) but never read by any
  behavioral code in the chapter (confirmed by search). A Python port
  should decide whether to keep this field for structural fidelity/future
  use (matching the Java record exactly) or drop it as genuinely unused;
  either is defensible, but if kept, its unused status should be noted in
  a docstring/comment so a future reader doesn't assume it's wired up to
  the charging-fee-assignment logic (which is actually unconditional --
  every arrival redraws `FeeEnum.random()` uniformly, with no probability
  gate at all).
* **`n_steps` off-by-one loop length** (section 6, point 4) -- easy to
  implement as a cleaner `for step in range(max_steps)` in Python, which
  would silently run one fewer step than Java's do-while. Since
  `forRunning()` uses `max_steps=100_000`, a single step's difference is
  behaviorally invisible in aggregate statistics but would make an exact
  step-count/array-length regression test fail; preserve the do-while
  semantics exactly (`while True: ... if terminal: break`, checking
  termination on the pre-step state) rather than a `for` loop with an
  off-by-one-different range.
* **Two-timescale learning rate structure is easy to collapse by
  accident** -- with `forRunning()`'s action-value and exploration
  schedules both non-decaying (start==end) and only the average-reward
  learning rate actually decaying, a translator skimming for "the decay
  schedule" might assume all three behave identically since they're built
  through the same `LogarithmicDecay.of(...)` call; the parameter *values*
  (not the code structure) are what make two of the three schedules
  effectively constant. Verify against `TrainerParametersFactory.forRunning()`'s
  literal `(0.01, 0.01)` / `(0.3, 0.3)` pairs, not just the schedule class
  used.
* **`MeasuresParkingTrainingEnum.EPISODE`'s misleading name** -- maps to
  `pm.step()` (the step index), not an episode index; since this task has
  no episodes, a Python port's equivalent enum member should probably be
  named `STEP` rather than literally transliterating `EPISODE`, even
  though it's a rename rather than a behavior change -- flag as a
  reasonable naming correction consistent with `CLAUDE.md`'s "prefer
  idiomatic ... not a literal Java-to-Python translation", not something
  the Java source forces verbatim.
* **No lightweight `TrainerParametersFactory.forTest()`** -- every ch8
  test that needs trainer parameters uses `forRunning()`'s full 100,000-step-horizon
  schedules (even though `ParkingParametersFactory.forTest()`/
  `AgentParkingParametersFactory.forTest()` exist and are used for
  non-trainer-parameter tests). A Python `test_runner_smoke.py`
  (per `CLAUDE.md`'s "Runner smoke tests should use small workloads")
  will need to construct its own small-`max_steps` parameter bundle
  (e.g. `ParkingParametersFactory.for_test()` combined with
  freshly-built, short-horizon `LogarithmicDecay` schedules) rather than
  reusing `TrainerParametersFactory.for_running()` outright, since that
  Java factory has no small-scale counterpart to mirror.
