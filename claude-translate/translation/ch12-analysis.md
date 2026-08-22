# Chapter 12 Analysis (Java -> Python)

Analysis only. No Python or Java files were created or modified.

## 1. Chapter purpose

Chapter 12 introduces **neural-network function approximation** for
value-based RL, built on Deeplearning4j (DL4J) in Java. It has two
independent parts:

* A minimal **neural contextual bandit** (`chapters.ch12.domain.bandit`):
  the two-armed bandit environment from chapter 10, but instead of a
  tabular action-value memory, Q-values are fit with a tiny one-layer
  DL4J network (a dummy constant input -> 2 linear outputs, MSE loss,
  Adam updater). Purpose: show the basic mechanics of fitting Q-values
  with a neural net, updating **only** the Q-value of the action that was
  actually sampled (target = network's own prediction, with just the
  sampled action's slot overwritten by the observed reward).
* A full **inverted-pendulum swing/balance control problem**
  (`chapters.ch12.domain.inv_pendulum`) trained with a **DQN-style
  agent**: replay buffer, target network, mini-batch fitting, decaying
  exploration and learning-rate schedules. This is the chapter's main
  example. Discrete torque action (`CCW`, `N`, `CW`), continuous
  `(angle, angular_speed)` state, symplectic-Euler physics.

RL concepts demonstrated: neural Q-value fitting (bandit warm-up), DQN
with experience replay and a periodically-synced target network,
Double-DQN-style target computation (best action chosen by the **live**
network, evaluated with the **target** network), input normalization for
a neural net, decaying random-exploration probability and decaying
learning rate (`LogarithmicDecay`, reused from earlier chapters).

`docs/chapter-12.md` is accurate against the source for everything
checked, with one useful pre-existing callout worth repeating: the
animation package has harmless unused imports from chapter 11
(`AgentLunar`, `StateLunar`, `MultiStepResult`) and
`RunnerBanditValueTrainer` has an unused `ProjectPropertiesReader`
import -- cosmetic Java-side leftovers, not behavior, and irrelevant to
translation. Two behavioral issues **not** mentioned in the doc were
found during this analysis and are detailed in `## 6` / `## 10`:

* A real asymmetric-scaling bug in `StartStateSupplierEnum`'s
  `RANDOM_FEASIBLE_ANGLE_ZERO_SPEED` and `RANDOM_FEASIBLE_ANGLE_AND_SPEED`
  (speed dimension only) cases.
* A discarded `.withMaxTime(20)` call in
  `TrainerDependenciesFactory.createForTrainerRunning` (records are
  immutable; the result of the `with...` call is never assigned), meaning
  `RunnerPendulumTrainer` actually trains with `maxTime=10` (from
  `createForTrainerTest`), not the apparently-intended `20`, while the
  animation variant (`createForAnimation`) applies the same call
  correctly.

## 2. Relevant Java files

### CHAPTER -- bandit (`chapters.ch12.domain.bandit`)

* `trainer.BanditActionValueMemory` -- one-layer DL4J `MultiLayerNetwork`
  (`OutputLayer` only, no hidden layer), `nIn=1` (dummy constant input),
  `nOut=2` (left/right Q-values), `Activation.IDENTITY`, `MSE` loss,
  `Adam` updater, seed 42. `fit(dataSet)`, `predict(input)`.
* `trainer.BanditActionValueTrainer` -- `train()` loops `nEpochs`: builds
  a `batchSize`-row training batch via `createTrainDataBatch`
  (all-ones dummy input), fits the network, records
  `(loss=model.score(dataSet), valueLeft, valueRight)` (read from a
  fresh 1-row all-ones prediction) each epoch. **Key feature** (comment
  in source): each batch row starts from the network's **own current
  predictions** (`getTargetBatchStartingFromPredictionsToNotAffectNonAppliedActions`)
  and only the sampled action's column is overwritten with the observed
  reward -- so gradient only flows through the taken action's output.
* `trainer.BanditTrainerDependencies` -- bundles memory, environment,
  params, `CpuTimer`, and a **seeded** `Random(0)` used only to pick
  action 0/1 with 50/50 probability (`getActionZeroOrOne`) -- note this
  seeded RNG is distinct from the environment's own (unseeded) coin-flip
  randomness inherited from chapter 10's `EnvironmentBandit`.
* `trainer.BanditTrainerParameters` -- `nEpochs, learningRate, batchSize,
  nEpochsBetweenLogging`.
* `environment.EnvironmentBanditWrapper` -- thin adapter:
  `step(int action) -> double reward`, wraps chapter 10's
  `EnvironmentBandit`/`ActionBandit` unchanged (`ActionBandit.fromIndex`).

### CHAPTER -- inverted pendulum, environment (`chapters.ch12.domain.inv_pendulum.environment`)

* `core.EnvironmentPendulum.step(state, action)`:
  * Physics (semi-implicit/symplectic Euler, `getStateNew`):
    `angleAcc = (torque + length/2 * sin(angle) * m * g) / inertia`;
    `angleSpdNew = angleSpd + angleAcc*dt`; `angleNew = angle +
    angleSpdNew*dt` (note: uses the **new** speed to update angle --
    that is the "symplectic" part); `nSteps += 1`.
  * `isFail = |angleNew| > angleMax`; `isTerminal = isFail OR nSteps >=
    maxSteps`.
  * **Reward** = `lambdaEnLoss * (-|torque * angleSpdNew| * dt) +
    lambdaFail * (isFail ? rewardFail : 0)`. `rewardStep` field exists on
    `PendulumParameters` but is **never referenced** in the reward
    formula anywhere in the chapter (always set to `0` by every factory
    method) -- dead parameter, safe to keep for structural parity but
    it has zero effect.
* `param.PendulumParameters` -- record: `inertia, length, m, dt, g,
  rewardFail, rewardStep (dead, see above), angleMax, angleSpeedMax,
  lambdaEnLoss, lambdaFail, maxTime`. `maxSteps() = int(maxTime/dt)`.
  `thetaSpace(n)` / `thetaSpaceInDegrees(n)` -- evenly spaced over
  `[-angleMax, angleMax]`. `narrowSpdSpace(n)` /
  `narrowSpdSpaceInDegPerSec(n)` -- evenly spaced over `[-angleSpeedMax/4,
  angleSpeedMax/4]` (a **narrower** window than the full speed range, used
  only for heat-map axes).
* `core.StatePendulum` -- wraps `VariablesPendulum(angle, angularSpeed,
  nSteps)`. `ofStart(angle, angularSpeed)` (nSteps=0), `of(angle, speed,
  nSteps)`, `asList() = [angle, angularSpeed]`, `getStatePendulumList`
  (batch constructor from list-of-lists, used by test data factories).
* `core.ActionPendulum` -- enum `CCW(torque=-2), N(torque=0), CW(torque=2)`,
  `getAllActions()` returns `[CCW, N, CW]` in that fixed order (index 0,1,2
  -- this ordering is load-bearing: it's how the network's 3 outputs map
  to actions everywhere, including `RecorderTrainerPendulum`'s
  `q0ccw/q0n/q0cw` fields). `random()` picks uniformly among the 3.
* `core.StepReturnPendulum` -- `(stateNew, isFail, isTerminal, reward)`.
* `startstate_supplier.StartStateSupplierEnum` -- 6 variants (see `## 6`
  for the asymmetric-scaling bug in 2 of them):
  `ZERO_ANGLE_ZERO_SPEED` (0,0); `SMALL_ANGLE_ZERO_SPEED`
  (`ANGLE_CAN_RECOVER=0.01`, 0); `GIVEN_ANGLE_ZERO_SPEED` (via
  `ofStartAngle(angle)`, used only by the evaluator runners with a fixed
  eval angle); `RANDOM_SMALL_ANGLE_ZERO_SPEED` (uniform in
  `[-0.01,0.01]`, 0 -- used by `createForTest`/`createForTrainerTest`);
  `RANDOM_FEASIBLE_ANGLE_ZERO_SPEED`, `RANDOM_FEASIBLE_ANGLE_AND_SPEED`
  (both need `PendulumParameters`, used by `HyperParametersPendulum`'s
  "random start" training mode and by `MockedTrainDataFactory`).

### CHAPTER -- inverted pendulum, agent (`chapters.ch12.domain.inv_pendulum.agent`)

* `core.AgentPendulum` -- bundles `AgentParameters, TrainerParameters,
  memory (live AgentMemory), memoryTar (target AgentMemory),
  PendulumScaler`. `of(ap,tp)` builds both networks and immediately
  **copies live -> target** so they start identical.
  * `chooseAction(state, probRandom)`: with probability `probRandom`
    return `ActionPendulum.random()`, else `chooseActionNoExploration`.
  * `chooseActionNoExploration(state)`: arg-max Q-value from the **live**
    memory.
  * `read(state)` -> live memory's `List<ActionAndItsValue>` (3 entries,
    same order as `ActionPendulum.getAllActions()`).
  * `readTargetMemory(state)` -> same but from the **target** memory.
  * `readValue(state)` -> max Q over live memory (used only for the
    animation's live value display).
  * `fit(states, actionsAndTargets, lr)`: normalizes each state via the
    scaler, builds a DL4J `DataSet` whose target rows **start from the
    target memory's own predictions** for those inputs
    (`createOutData`, mirrors the bandit trainer's "only update the taken
    action" pattern) with only the acted-on action's column overwritten
    by the passed-in target value, shuffles, fits the **live** memory at
    learning rate `lr`.
  * `copyParamsToTargetNet()` / `copyParamsFromTargetNet()` -- full
    weight copy in either direction.
  * Q-value **denormalization is commented out** in both `getActionAndItsValues`
    (reading) and `createOutData` (writing) -- i.e. despite
    `AgentParameters.valueMin` and a `scaler`/`PendulumScaler` existing
    that *could* rescale Q-values, the live code path uses **raw,
    unscaled** network outputs as Q-values everywhere; only the network
    **inputs** (angle, angular speed) are normalized. Preserve this: do
    not "complete" the commented-out output scaling.
* `memory.AgentMemory` -- DL4J `MultiLayerNetwork` wrapper: input `Dense`
  layer (`nIn=nInputs=2, nOut=nHiddenUnits`, ReLU) -> `nHiddenLayers`
  additional `Dense(nHiddenUnits,nHiddenUnits,ReLU)` layers (0 by default
  per `HyperParametersPendulum.N_HIDDEN_LAYERS=0`) -> `OutputLayer(MSE,
  IDENTITY, nIn=nHiddenUnits, nOut=nOutputs=3)`. `Adam` updater seeded
  with the trainer's **initial** learning rate
  (`tp.learningRateStartEnd().getFirst()`) at construction time; `fit(dataSet,
  lr)` calls `model.setLearningRate(lr)` before each `model.fit(dataSet)`
  call (single gradient step per call, full-batch over whatever rows are
  passed in -- DL4J's default is one epoch per `fit` call). `loss() =
  model.score()`. `copy(other)` copies all network parameters
  (weights+biases) wholesale.
* `memory.PendulumScaler` -- two `ScalerLinear`s: angle
  `[-angleMaxMagnitude, angleMaxMagnitude] -> [netInMin, netInMax]`;
  angular speed `[-angularSpeedMaxMagnitude, angularSpeedMaxMagnitude] ->
  [netInMin, netInMax]`. `ScalerLinear` itself (`core.foundation.gadget.math`)
  is a generic `out = m*in + b` affine map solved from
  `(d0,d1)->(r0,r1)`; **not yet ported to Python core** (see `## 4`).
* `memory.ActionAndItsValue` -- `(action, value)` record;
  `findActionValue(action, list)` linear search, throws if absent.
* `param.AgentParameters` -- `nHiddenLayers, nInputs, nHiddenUnits,
  nOutputs, angleMaxMagnitude, angularSpeedMaxMagnitude, valueMin (unused
  -- see above), netInMin, netInMax`.
* `evaluator.PendulumAgentEvaluator` -- `evaluate(timeMax, startStateSupplier)`:
  runs the agent **greedily** (`chooseActionNoExploration`, no
  exploration) from a start state for up to `Counter.ofMaxCount(int(timeMax/dt))`
  steps or until `isFail`; records a `MeasuresPendulumSimulation` every
  `N_STEPS_BETWEEN_RECORDING=1` steps (i.e. every step); returns
  `isFail` (boolean). Note the recorded state/action pair for step *i* is
  the **pre-step** state and the action taken from it (recorded before
  advancing `state = sr.stateNew()`), consistent with
  `MeasuresPendulumSimulation.of(state, action, params)` reading
  `state.nSteps()` for its `time` field (so the very first recorded
  point is at `time=0`).

### CHAPTER -- inverted pendulum, trainer (`chapters.ch12.domain.inv_pendulum.trainer`)

* `core.ExperiencePendulum` -- `(state, action, stepReturn)` +
  `reward()/isTerminal()/stateNew()` accessors.
* `core.MiniBatch` -- thin `Iterable<ExperiencePendulum>` wrapper +
  `getStateList()`, `contains`. No added value over a plain Python
  `list[ExperiencePendulum]`.
* `core.ReplayBuffer` -- `sampleMiniBatch()`: samples
  `min(buffer.size(), sizeMiniBatch)` items **with replacement** (each
  drawn independently via `getRandomIndexInBuffer`, so duplicates within
  one mini-batch are possible). `add(e)` appends. `maybeDeleteOldExperience()`:
  if `isFull()` (`size() > maxSizeReplayBuffer`, i.e. **strictly greater
  than**, so the buffer is allowed to reach exactly `maxSizeReplayBuffer`
  before the first eviction), removes **one random** element (not
  necessarily the oldest -- despite the name, eviction is uniform-random,
  not FIFO).
* `core.TargetCalculator.calculateTargets(miniBatch)` -- **Double-DQN-style**
  target: for each experience, `aBest =
  agent.chooseActionNoExploration(stateNew)` (action selection via the
  **live** network), then `valueBestAction =
  agent.readTargetMemory(stateNew)`'s value **for that same `aBest`**
  (value evaluation via the **target** network) -- this
  select-with-live/evaluate-with-target combination is the DQN variant
  used here (not vanilla DQN's "target network picks and evaluates the
  best action"). `targetValue = isTerminal ? reward : reward +
  discountFactor * valueBestAction`.
* `core.TrainerDependencies` (record) -- bundles `agent, environment,
  trainerParameters, startStateSupplier, timer (CpuTimer), randomDecay
  (LogarithmicDecay over probRandomActionStartEnd), learningDecay
  (LogarithmicDecay over learningRateStartEnd)`, both decays scheduled
  over `[0, nEpisodes]`. `probRandom(ei) = randomDecay.calcOut(ei)`.
  `miniBatchDependantLearningRate(ei) = learningDecay.calcOut(ei) *
  sizeMiniBatch / sizeMiniBatchNominal` (a batch-size-adjusted learning
  rate -- if `sizeMiniBatch == sizeMiniBatchNominal` this is just the
  plain decayed LR; every factory sets them equal, so this scaling factor
  is always `1.0` in the actual runners/tests, but preserve the formula).
  `fitAgentMemory(mb, lr, targets)`: **only fits if `mb.size() >=
  sizeMiniBatch`** (i.e. skips fitting entirely while the replay buffer
  is still smaller than one full mini-batch). `maybeCopyToTargetNetwork(i)`:
  copies live -> target when `i % episodesBetweenTargetUpdates == 0`
  (fires on episode 0 too, redundant with the initial copy in
  `AgentPendulum.of`, harmless).
* `core.TrainerPendulum.train(animation)` -- **the main training loop**,
  see `## 6` for the precise per-step ordering (critical: mini-batch is
  sampled and fit **before** the current step's experience is added to
  the replay buffer).
* `param.TrainerParameters` -- `learningRateStartEnd (Pair), discountFactor,
  nEpisodes, probRandomActionStartEnd (Pair), episodesBetweenTargetUpdates,
  sizeMiniBatch, sizeMiniBatchNominal, maxSizeReplayBuffer, minMaxReward
  (unused by any read code found in this chapter -- appears vestigial,
  only ever set by `createForTrainerTest`, never read)`.

### FACTORY (`chapters.ch12.factory`)

* `HyperParametersPendulum` -- top-level runner knobs: `nHiddenLayers,
  nHiddenUnits, isFailPenalty, isRandomStart, nEpisodes,
  learningRateStartEnd, sizeMiniBatch`. Presets: `FAIL_PEN_START_UPRIGHT`
  (`nHiddenLayers=0, nHiddenUnits=32, isFailPenalty=true,
  isRandomStart=false, nEpisodes=250, lr=(0.01,0.001), sizeMiniBatch=32`),
  `CLOSE_TO_REF_START_UPRIGHT` (same but `isFailPenalty=false`),
  `FAIL_PEN_START_RANDOM` (= `FAIL_PEN_START_UPRIGHT` with
  `isRandomStart=true`) -- **this is the preset both `RunnerPendulumTrainer`
  and `RunnerPendulumAnimation` actually use.**
* `PendulumParametersFactory` -- `createForTest()` (`inertia=0.33,
  length=1, m=1, dt=0.01, g=9.81, rewardFail=-100, angleMax=pi/4,
  angleSpeedMax=3, lambdaEnLoss=1, lambdaFail=1, maxTime=5`);
  `createForTrainerTest()` (`dt=0.1, maxTime=10, lambdaEnLoss=0,
  rewardFail=-1`, angleMax unchanged); `createForTrainerRunningFailPenalty()`
  (`lambdaEnLoss=0.1` on top of trainer-test); `createForTrainerRunningCloserToRefReward()`
  (additionally `lambdaFail=0`, i.e. reward is *purely* the energy-loss
  shaping term, no fail penalty at all).
* `AgentParametersFactory` -- `createForTest()` (`nInputs=2,
  nHiddenLayers=0, nHiddenUnits=64, nOutputs=3, angleMaxMagnitude=1,
  angularSpeedMaxMagnitude=2, valueMin=-100, netInMin=-1, netInMax=1`);
  `createForTrainerTest()` (same but `angularSpeedMaxMagnitude=8`);
  `createForTrainerRunning(nHiddenLayers, nHiddenUnits)` overrides those
  two fields on top of trainer-test.
* `TrainerParametersFactory` -- `createForTest()` (`lr=(0.1,0.1) [flat],
  discountFactor=0.9999, nEpisodes=100, probRandom=(0.1,0.01),
  episodesBetweenTargetUpdates=20, sizeMiniBatch=sizeMiniBatchNominal=32,
  maxSizeReplayBuffer=50000`); `createForTrainerTest()` (`lr=(0.01,0.01)
  [flat], discountFactor=0.99, probRandom=(0.5,0.001),` rest same, plus
  `minMaxReward=(-1,1)`); `createForTrainerRunning(nEpisodes, lrPair,
  sizeMiniBatch)` overrides `nEpisodes`, forces `probRandom=(0.5,0.01)`,
  and sets `lr=lrPair, sizeMiniBatch=sizeMiniBatch` on top of
  trainer-test (`discountFactor` stays `0.99`, `sizeMiniBatchNominal`
  stays `32` regardless of the passed-in `sizeMiniBatch` -- so if a
  caller ever passed a `sizeMiniBatch != 32`, the "batch-size-adjusted
  learning rate" formula in `TrainerDependencies` would actually kick in;
  it doesn't for the shipped `HyperParametersPendulum` presets, which all
  use `SIZE_MINI_BATCH=32`).
* `TrainerDependenciesFactory` -- `createForTest()`,
  `createForTrainerTest()` (both wire `RANDOM_SMALL_ANGLE_ZERO_SPEED` as
  start-state supplier), `createForTrainerRunning(hp)` (see `## 1`/`## 6`
  for the discarded-`withMaxTime(20)` bug -- **maxTime stays 10, not
  20**, for this path), `createForAnimation(hp)` (same construction but
  correctly applies `withMaxTime(20)`). Both `createForTrainerRunning`
  and `createForAnimation` pick pendulum params by `isFailPenalty` and
  pick the start-state supplier by `isRandomStart`
  (`RANDOM_FEASIBLE_ANGLE_AND_SPEED.of(pendulumParameters)` vs.
  `SMALL_ANGLE_ZERO_SPEED.create()`).
* `ManyLinesChartCreatorFactory` -- 3 pre-styled `ManyLinesChartCreator`
  factories (simulation / evaluator / action-values); pure chart-styling
  boilerplate over `core.plotting_core`, translates to matplotlib figure
  setup, no algorithmic content.
* `MockedTrainDataFactory` -- synthetic state/target data used **only**
  by this chapter's unit tests (`TestAgentPendulum`, `TestAgentMemoryFitting`,
  `TestTargetCalculator`), not by any runner: fixed 8-row `getListOfInputs()`,
  several `getActionValueList*` variants that label each row by a simple
  angle-sign rule (`|angle|<eps & |spd|<eps -> N`; `angle<0 -> CW` (in
  `getActionValueList`, value 10) or `CCW` (in
  `getActionValueListNegValues`, value -10); `angle>0` mirrored), plus
  `getListOfRandomInputs(n, pp)` (draws from
  `RANDOM_FEASIBLE_ANGLE_AND_SPEED`) and `getActionValueListWithValue`
  (random action, fixed value, used to pin the whole Q-surface to one
  constant for `TestTargetCalculator`'s setup).

### PLOTTING (`plotting_bandit`, `plotting_invpend`)

See `## 8`.

### ANIMATION (`chapters.ch12.animation`) -- out of scope

`AnimationPendulum`, `PendulumParams`, `SoundsPendulum` (+ 2 bundled
`.wav` files) drive a live Swing animation with sound, built on
`core.animation`. Per `CLAUDE.md` ("Animations are not required") and
the pattern established in chapters 4/6/10/11 (no Python animation
runner created for any prior chapter's `*Animation` Java runner), **do
not translate** `chapters.ch12.animation` or `RunnerPendulumAnimation`'s
animation-specific parts. `TrainerPendulum.train()` (no-arg) already
exists as the non-animated entry point
(`train(AnimationPendulum.empty())`), so the Python `train()` needs no
animation parameter at all.

### TEST (`src/test/java/chapters/ch12`)

See `## 7`.

## 3. Runnable examples

* **`RunnerBanditValueTrainer`** (`src/run/java/ch12`) -- simplest
  example, good entry point. `envParams =
  FactoryEnvironmentParametersBandit.veryHighLeftProbability()` (chapter
  10 factory, reused unchanged); `trainerParams =
  BanditTrainerParametersFactory.produce()` (`nEpochs=2000,
  learningRate=0.01, batchSize=1, nEpochsBetweenLogging=500`); builds
  deps, trains, logs elapsed time, plots `LOSS, VALUE_LEFT, VALUE_RIGHT`
  as filtered error-band charts (`N_WINDOWS_FILTERING=10`) via
  `ErrorBandPlotterNeuralBandit`.
* **`RunnerPendulumSimulation`** -- **no learning**, pure physics/plot
  sanity check. `parameters = PendulumParametersFactory.createForTest()`;
  starts from `SMALL_ANGLE_ZERO_SPEED`; runs a **fixed hand-written
  policy** for `N_STEPS=150` steps: `action = CCW if state.angle() >
  angleTorqueActivation else N`, where `angleTorqueActivation =
  angleMax * MAX_ANGLE_FRACTION (0.2)` -- i.e. a simple bang-bang
  controller that only ever pushes counter-clockwise once the angle
  exceeds 20% of the max allowed angle, otherwise applies no torque
  (note: this controller can only ever slow a *positive*-angle fall, not
  a negative one -- consistent with it being a physics/plotting demo, not
  a real controller). Records every `N_STEPS_BETWEEN_RECORDING=10`-th
  step. Plots angle/angular-speed/max-angle vs. time on one chart.
* **`RunnerPendulumTrainer`** (**the main DQN example**) --
  `HYPER_PAR = HyperParametersPendulum.FAIL_PEN_START_RANDOM`; builds
  deps via `TrainerDependenciesFactory.createForTrainerRunning(HYPER_PAR)`
  (subject to the maxTime=10-not-20 bug, `## 1`/`## 6`); trains; logs
  time; evaluates once from `GIVEN_ANGLE_ZERO_SPEED.ofStartAngle(0.4)`
  for `TIME_MAX_EVAL=10` (seconds); if the evaluation fails, prints
  "Pendulum failed!" and **returns without plotting anything**; otherwise
  plots training-progress curves (`RETURN, TIME, LOSS`, plus the 3
  action-values-at-state-(0,0) lines) via `TrainerPlotter`, the single
  evaluation trajectory (`theta, torque, angular speed` vs. time in ms),
  and 2 heat maps (torque/policy, value) via `PendulumAgentMemoryPlotter`.
* **`RunnerPendulumAnimation`** -- identical setup/plotting to
  `RunnerPendulumTrainer` but via `createForAnimation(HYPER_PAR)` (so
  `maxTime=20` is correctly applied here) and drives training through
  `AnimationPendulum`. **Out of scope for translation** (see `## 2`); if
  a Python runner is created at all for parity, it should be a thin
  no-animation duplicate of `runner_pendulum_trainer.py` at most, or
  simply omitted, consistent with prior chapters.

## 4. Required core dependencies

### Already translated in Python (`src/core`), directly reusable

* `core/gadget/cond/counter.py` (`Counter.of_max_count`, `is_not_exceeded`,
  `increase`) -- matches `PendulumAgentEvaluator`'s step-count loop guard
  exactly.
* `core/gadget/math/logarithmic_decay.py` (`LogarithmicDecay.of(out_start,
  out_end, time_end)`, `.calc_out(time)`) -- exact match for
  `TrainerDependencies`'s `randomDecay`/`learningDecay` schedules.
* `core/util/math_util.py` -- check for an existing `clip`; if present,
  reuse for any clamping needed (this chapter doesn't clip gradients/TD
  errors the way chapter 11 does, but double-check before adding anything
  new).

### Missing / needs chapter-local or new-core addition

* **`ScalerLinear`** (Java `core.foundation.gadget.math.ScalerLinear`) --
  **no Python port exists yet** anywhere in `src/core`. Trivial: `out =
  m*in + b` solved from `(d0,d1)->(r0,r1)`, with `calc_out`/`calc_in`
  (inverse) methods. Used only by `PendulumScaler` in this chapter, but
  it is a small, generic, reusable piece of math -- add it to
  `src/core/gadget/math/scaler_linear.py` (matches the existing
  `core/gadget/math/` package it lives in on the Java side) rather than
  inlining it in the chapter, per `CLAUDE.md`'s "do not create
  chapter-local copies of shared core functionality."
* **Neural-network function approximation** (Java: DL4J
  `MultiLayerNetwork`, `core.nextlevelrl.neural.Dl4JUtil`) -- **this is
  the single biggest gap and the central design decision for this
  chapter.** There is no DL4J equivalent, and critically **no neural-net
  library is currently a project dependency at all**: `pyproject.toml`
  only lists `matplotlib` (runtime) and `pytest` (dev) -- no `torch`,
  `tensorflow`, `jax`, or `sklearn`, and a repo-wide search found zero
  existing imports of any such library. Every prior chapter's function
  approximation (RBF networks in ch9-11) is a small hand-rolled NumPy-free
  Python implementation with manual gradient-descent weight updates
  (`core/nextlevelrl/radial_basis/`), not a library wrapper. Two real
  options exist, and this decision should be made explicitly (by the
  user or by `core-converter`) before `chapter-converter` starts, not
  discovered mid-translation:
  1. **Add a minimal-dependency neural net** (e.g. hand-rolled NumPy dense
     feedforward net with manual backprop + Adam, mirroring the existing
     `Weights`/`WeightUpdater` style in `core/nextlevelrl/radial_basis/`
     and `core/gadget/training/`) as new `src/core/nextlevelrl/neural/`
     modules. This keeps the project dependency-light and consistent
     with its existing style, at the cost of writing a small MLP+Adam
     from scratch. Concretely needed: a dense layer with ReLU (hidden)
     and identity (output) activations, MSE loss, Adam optimizer,
     full-batch `fit(inputs, targets, lr)` doing exactly **one gradient
     step** per call (matching DL4J's one-`fit()`-call-equals-one-epoch
     default), and a `copy(other)`-style full-parameter clone (for the
     target network).
  2. **Add `torch` (or `numpy`+a tiny autodiff-free MLP) as a new
     dependency** and use its `nn.Sequential`/`Adam`/`MSELoss` directly.
     Faster to write, but a first-of-its-kind dependency addition to this
     project, and arguably less in the spirit of the existing
     from-scratch RBF-network style.

  Either way, the bandit network (0 hidden layers, 1 dummy input, 2
  linear outputs) is nearly trivial (plain linear regression with Adam);
  the pendulum network (0-1 hidden layers of up to 64 ReLU units, 2
  inputs, 3 outputs) needs a real (if small) hidden-layer capable
  implementation if `nHiddenLayers` is to be honored faithfully (default
  runner config uses `nHiddenLayers=0`, i.e. **no hidden layer at all**
  for the shipped `FAIL_PEN_START_RANDOM`/`FAIL_PEN_START_UPRIGHT`
  presets -- only test-only configs like `AgentParametersFactory.createForTest()`'s
  `nHiddenUnits=64` exercise a genuine hidden layer, and even that is
  paired with `nHiddenLayers=0` in every shipped factory method found in
  this chapter -- i.e. **no runner or test in this entire chapter actually
  constructs a network with `nHiddenLayers > 0`**). This significantly
  lowers the bar for option 1: a correct from-scratch implementation only
  strictly needs to support the 0-hidden-layer (single linear
  `input -> output`) case to reproduce every runner and test in this
  chapter exactly, though supporting `nHiddenLayers >= 1` generically is
  easy to include for completeness/parity with the Java `AgentMemory`
  API shape.
* Java-only, no Python equivalent needed (established pattern from prior
  chapters): `core.animation.*` (Swing/sound, `## 2`); `core.plotting_core.*`
  / `core.foundation.config.*` (`PathAndFile`, `PlotConfig`,
  `ConfigFactory.pathPicsConfig()`) -- Python pattern is `plt.show()` /
  `fig.savefig(...)` from interactive runners, no path-config layer;
  `core.foundation.gadget.timer.CpuTimer` -- trivial, if elapsed-time
  logging is wanted in the Python runner just use
  `time.perf_counter()` inline, no core module needed (no prior Python
  chapter has ported `CpuTimer`).
* `chapters.ch10.bandit.domain.environment` /
  `chapters.ch10.factory.FactoryEnvironmentParametersBandit` -- **already
  translated** (`src/chapters/ch10/bandit/domain/environment/environment_bandit.py`,
  `src/chapters/ch10/factory/factory_environment_parameters_bandit.py`),
  reuse directly for the neural bandit's environment, exactly as Java
  does. Confirm `factory_environment_parameters_bandit.py` has a
  `very_high_left_probability()` (or equivalent) matching Java's
  `veryHighLeftProbability()` used by `RunnerBanditValueTrainer`.

## 5. Architecture / dependency flow

Pendulum trainer (`RunnerPendulumTrainer` / `RunnerPendulumAnimation`):

```
run (RunnerPendulumTrainer, src/run/java/ch12)
  -> factory.TrainerDependenciesFactory
     -> factory.AgentParametersFactory / PendulumParametersFactory / TrainerParametersFactory
     -> domain.inv_pendulum.agent.core.AgentPendulum.of (2x AgentMemory: live + target)
     -> domain.inv_pendulum.environment.core.EnvironmentPendulum
     -> domain.inv_pendulum.environment.startstate_supplier.StartStateSupplierEnum
  -> domain.inv_pendulum.trainer.core.TrainerPendulum.train()
     -> per step: ReplayBuffer.sampleMiniBatch() -> TargetCalculator.calculateTargets()
        (live net picks best action, target net values it)
        -> AgentPendulum.fit() (only if minibatch full)
        -> THEN add this step's experience to the buffer, maybe evict
        -> periodic AgentPendulum.copyParamsToTargetNet()
     -> plotting_invpend.RecorderTrainerPendulum (per-episode measures)
  -> domain.inv_pendulum.agent.evaluator.PendulumAgentEvaluator.evaluate()
  -> plotting_invpend.TrainerPlotter / PendulumAgentMemoryPlotter
     -> core.plotting_rl / matplotlib (Python: replaces core.plotting_core/ChartSaver)
```

Neural bandit (`RunnerBanditValueTrainer`):

```
run (RunnerBanditValueTrainer, src/run/java/ch12)
  -> factory.BanditTrainerDependenciesFactory / BanditTrainerParametersFactory
     -> chapters.ch10.factory.FactoryEnvironmentParametersBandit (REUSED, ch10)
     -> domain.bandit.environment.EnvironmentBanditWrapper (wraps chapters.ch10 bandit env)
     -> domain.bandit.trainer.BanditActionValueMemory (tiny neural net)
  -> domain.bandit.trainer.BanditActionValueTrainer.train()
     -> plotting_bandit.BanditNeuralRecorder
  -> plotting_bandit.ErrorBandPlotterNeuralBandit
     -> core.plotting_rl / matplotlib
```

Suggested Python mirror in `## 9`.

## 6. Behavior that must be preserved

* **State vs. next state**: `ExperiencePendulum.state` is the state the
  action was chosen from; `stateNew()` is what `env.step` produced.
  `TargetCalculator` always bootstraps off `e.stateNew()`, never
  `e.state()`.
* **Reward timing**: reward is computed from the **new** state
  (`getReward(action, stateNew, isFail)` uses `stateNew.angularSpeed()`,
  not the pre-step speed) and is added to the episode's `rewardAccum`
  every step including the terminal step. There is no separate
  "success" bonus in this chapter (unlike chapter 11's lunar lander) --
  reward is purely `-lambdaEnLoss*|torque*newAngularSpeed|*dt +
  lambdaFail*(rewardFail if isFail else 0)`.
* **Update ordering -- the single most important detail in
  `TrainerPendulum.train()`'s inner loop**, per episode step:
  1. choose action from **current** state (`chooseAction`, live net,
     epsilon-random with the episode's `probRandom(ei)`, fixed for the
     whole episode -- **not** re-decayed within an episode);
  2. step the environment;
  3. sample a mini-batch **from the replay buffer as it stood before this
     step's experience was added**;
  4. compute targets for that mini-batch (`TargetCalculator`, uses live
     net for action selection + target net for valuation, both read at
     their **current**, not-yet-updated-this-step parameters);
  5. fit the agent (only if the sampled mini-batch is already full-size,
     i.e. `mb.size() >= sizeMiniBatch` -- early in training, while the
     buffer has fewer than `sizeMiniBatch` entries, **no fitting happens
     at all**, only experience accumulation);
  6. **only after fitting**, add this step's own experience to the
     replay buffer, then maybe evict one random old entry if now over
     capacity;
  7. advance to the new state, accumulate reward, check terminal.

  This means: the mini-batch used to fit at step *t* never includes step
  *t*'s own just-taken transition (it's added to the pool only after the
  fit call that step). Do not "simplify" this by adding-then-sampling.
* **Double-DQN-style target**: `aBest` is chosen by
  `agent.chooseActionNoExploration(stateNew)` which reads the **live**
  memory; its value is then read from `readTargetMemory(stateNew)` for
  that same `aBest` -- action *selection* uses the online network, value
  *evaluation* uses the target network. This is not vanilla DQN (which
  would use the target network for both) and not pure Double-DQN
  terminology-for-terminology either since there's no separate
  `argmax`/`gather` step in code, but the effect is the same
  select-live/evaluate-target combination; preserve exactly.
  `targetValue = reward` if terminal, else `reward + discountFactor *
  valueBestAction`.
* **Fit target construction** (`AgentPendulum.fit` /
  `createOutData`, and identically `BanditActionValueTrainer.createTrainDataBatch`):
  the training-batch labels for **every output slot** start from a fresh
  forward pass through the (target, for pendulum; live, for bandit --
  note this asymmetry) network on the batch's inputs, and only the
  slot(s) corresponding to the actually-taken action are overwritten with
  the computed target value. This is what makes the network's implicit
  loss gradient zero for all non-taken-action outputs on a given row --
  "only update the Q-value for the action taken" (verbatim Java comment,
  in both the bandit and pendulum trainers). A naive "set all 3 outputs
  to the TD target" implementation would be wrong and must not be used.
* **Q-value scaling**: network **inputs** (angle, angular speed) are
  normalized via `PendulumScaler`/`ScalerLinear` before being fed to the
  network; network **outputs** (Q-values) are used completely
  **unscaled/raw** everywhere (the corresponding
  `scaler.denormalizeValue`/`normalizeValue` calls are commented out in
  Java) -- do not introduce output scaling in the Python port even though
  `AgentParameters.valueMin` and the scaler machinery superficially imply
  it exists.
* **Learning rate / discount factor / exploration schedules**: both
  `probRandom` (exploration) and the mini-batch-dependent learning rate
  are `LogarithmicDecay` schedules evaluated **once per episode** (at
  `ei`, the episode index, over the domain `[0, nEpisodes]`), held fixed
  for every step within that episode -- not decayed per-step or
  per-environment-step. `discountFactor` itself is constant (no decay),
  `0.99` in every trainer-facing factory method (`0.9999` only in the
  lower-level `createForTest`).
* **Target-network sync**: `copyParamsToTargetNet()` fires when `episode
  % episodesBetweenTargetUpdates == 0` (default 20) -- a **full parameter
  copy**, not a soft/Polyak update. Also fires once more implicitly at
  agent construction time (`AgentPendulum.of` copies live -> target
  immediately so both start identical).
* **Replay buffer semantics**: sampling is **with replacement** (duplicate
  experiences possible in one mini-batch); eviction on overflow removes
  **one uniformly-random** element, not the oldest (despite "old" in the
  method name `maybeDeleteOldExperience`); the buffer is allowed to reach
  exactly `maxSizeReplayBuffer` before eviction triggers (`isFull() =
  size() > max`, strict greater-than).
* **Random-number handling**: pendulum-chapter randomness (`ActionPendulum.random()`,
  `chooseAction`'s epsilon draw, `ReplayBuffer`'s sampling/eviction
  indices, `StartStateSupplierEnum`'s random variants) is all **unseeded**
  (`Math.random()`-backed `RandUtil`), matching the "no seeding" pattern
  used throughout this Python port. The **bandit** trainer's action
  selection (`getActionZeroOrOne`), however, **is seeded** (`new
  Random(0)` in `BanditTrainerDependenciesFactory.produce`) -- this is a
  deliberate deterministic-reproducibility choice specific to
  `BanditTrainerDependencies` and should be preserved (e.g. Python
  `random.Random(0)` instance passed through the dependency bundle,
  rather than module-level `random.seed(...)`, so it doesn't affect
  unrelated randomness elsewhere).
* **Episode reset logic**: each episode starts fresh from
  `startStateSupplier.getStartState()` (a new draw every episode for
  random-start variants); `StatePendulum.nSteps` resets to 0 at the start
  of every episode via `ofStart`; there is no persistent state carried
  between episodes other than the replay buffer and the two networks'
  weights.
* **Terminal conditions**: `isTerminal = isFail (|angle| > angleMax) OR
  nSteps >= maxSteps` -- an episode can end either by falling over
  (angle limit) or by simply running out the clock at `maxSteps =
  int(maxTime/dt)`; running out the clock is **not** a failure
  (`isFail` stays `false` in that case) even though it also ends the
  episode.
* **`StartStateSupplierEnum` asymmetric-scaling bug** (found during this
  analysis, not mentioned in `docs/chapter-12.md`) -- decide explicitly
  whether to reproduce it literally or fix it, and document the choice
  (see `## 10` for full detail); this affects the actual sampled-angle
  distribution for `RANDOM_FEASIBLE_ANGLE_ZERO_SPEED` (angle only) and
  `RANDOM_FEASIBLE_ANGLE_AND_SPEED` (speed dimension only; that variant's
  angle draw is correctly symmetric).
* **`createForTrainerRunning`'s discarded `withMaxTime(20)`** (found
  during this analysis) -- `RunnerPendulumTrainer` actually trains with
  `maxTime=10` (inherited from `createForTrainerTest`), not `20`,
  because `PendulumParameters` is an immutable record and the `with...`
  call's result is never assigned back. `RunnerPendulumAnimation`'s
  `createForAnimation` does **not** have this bug (`environment =
  EnvironmentPendulum.of(pendulumParameters.withMaxTime(20))`, correctly
  chained). See `## 10` for the translation decision this implies.

## 7. Existing Java tests

`src/test/java/chapters/ch12/`:

* `TestEnvironmentPendulum` -- upright + zero torque -> stays put, zero
  reward; upright + CW torque -> positive angle & speed, negative reward
  (energy-loss term always penalizes nonzero torque*speed); upright + CCW
  -> mirror image; starting just below `angleMax` with CW torque pushes
  past `angleMax` -> `isFail=isTerminal=true`, `reward < rewardFail`
  (i.e. the fail penalty plus a nonzero energy-loss term, strictly more
  negative than `rewardFail` alone).
* `TestAgentPendulum` -- fits the agent 50x on `MockedTrainDataFactory`'s
  8-row negative-value dataset, then checks: at `(0,0)` all three
  Q-values are near 0 (loose tolerances, `TOL_LOW=2, TOL_HIGH=5`); at
  `(-1,0)` `CCW`'s Q-value is near `-10` (others near 0); at `(1,0)`
  `CW`'s Q-value is near `-10` (others near 0); `chooseActionNoExploration((0,0))
  == N`; `chooseAction` with `probRandom=1.0` returns *some* valid
  action; `copyParamsFromTargetNet()` changes the live net's readout for
  a probe state (since target starts different from a freshly-fit live
  net); `copyParamsToTargetNet()` then `copyParamsFromTargetNet()` is a
  round-trip that leaves the live net's readout **unchanged** (both ops
  together are a no-op). These loose numeric-tolerance tests are exactly
  the kind that will need a working neural net (option in `## 4`) to
  reproduce faithfully -- a good target for `python-test-writer` since
  they exercise the *shape* of learned Q-values, not floating-point-exact
  values, so should port cleanly regardless of the NN library choice.
* `TestAgentMemoryFitting` -- lower-level, same idea but directly against
  `AgentMemory` (200 fit iterations, `TOL=2`, checks e.g. input `(0,0) ->
  output[idxN]=10` and both other outputs `~0`). Also a good behavioral
  test once the NN implementation exists.
* `TestMiniBatch` -- trivial container tests (`size`, `getStateList`,
  iteration order, `contains`) -- port as plain-`list` behavior checks or
  drop if `MiniBatch` collapses to a bare Python list (see `## 9`).
* `TestReplayBuffer` -- `size()` starts at 0, grows with `add`;
  `sampleMiniBatch()` returns exactly `sizeMiniBatch` items once the
  buffer has >= that many entries; `add`+`sampleMiniBatch().contains(...)`
  sanity check; filling to `maxSizeReplayBuffer+1` then calling
  `maybeDeleteOldExperience()` once brings size back down to exactly
  `maxSizeReplayBuffer` (confirms the strict-greater-than `isFull()`
  threshold and single-eviction-per-call semantics).
* `TestPendulumScaler` -- `angleMaxMagnitude=1, netIn=[-1,1]` so
  `normaliseAngle(0.5) == 0.5` (identity map, since domain already equals
  range); `angularSpeedMaxMagnitude=2` so `normaliseAngularSpeed(0.5) ==
  0.25` (half-scale) -- good ground-truth numeric test for the new
  `ScalerLinear` port.
* `TestStartStateSupplierEnum` -- `ZERO_ANGLE_ZERO_SPEED` -> `(0,0)`;
  `SMALL_ANGLE_ZERO_SPEED` -> `(0.01, 0)`; `RANDOM_FEASIBLE_ANGLE_ZERO_SPEED`
  -> `speed==0`, `|angle| < angleMax` (note: this test only checks the
  *upper bound* loosely and would **not** catch the asymmetric-scaling
  bug described in `## 6`/`## 10` -- a tighter test bounding the angle to
  the *intended* symmetric range, or asserting the empirical distribution
  matches `[-angleMax*K_ANGLE, angleMax*K_ANGLE]`, would be a genuine
  behavioral improvement worth adding per `CLAUDE.md`'s "add small
  behavioral tests when useful", once the intended-vs-actual-range
  ambiguity is resolved with the user, see `## 10`).
* `TestStatePendulum` -- `ofStart`/`of` field assignment, `toString()`
  format (`"State{nOccupied=1.1, angularSpeed=2.111}"` -- 3 decimal
  digits rounding; note "nOccupied" is a leftover/copy-paste label from
  grid-world code, not "angle" -- Python port should use a sensible
  `angle=` label instead, this is cosmetic Java debt not worth
  replicating verbatim).
* `TestTargetCalculator` -- fits the agent's live+target nets to a
  constant `-50` Q-value everywhere (200 iterations, periodic
  live->target sync) as setup, then: confirms `agent.read((0,0))` reads
  back `~-50` for all 3 actions; a **hand-built** non-terminal experience
  (`reward=100`, `stateNew=(1,1)`, probe value pinned to `-50`) yields
  `targetValue ~= reward + discountFactor*(-50)`; the terminal-variant of
  the same experience yields `targetValue ~= reward` (bootstrap term
  dropped entirely for terminal transitions) -- **the most important
  numeric test for `TargetCalculator`**, should be ported with matching
  tolerances (`TOL=10`, loose because it depends on the underlying NN's
  fit quality).
* `TestTrainer` -- `whenTrained_thenCanGoMultipleSteps` is
  **`@Disabled`** in Java (no active end-to-end training assertion
  exists for the full `TrainerPendulum.train()` loop in the Java test
  suite at all). If a Python end-to-end smoke test is added per
  `CLAUDE.md`'s "add small behavioral tests when useful" guidance (a good
  idea, since there is currently zero coverage of the actual training
  loop, ordering, or convergence), keep it small (few hundred episodes at
  most, `createForTrainerTest`-scale parameters) and treat it as new
  coverage, not a literal translation of a disabled test.
* `TestTrainerDependencies` -- trivial non-null / non-empty smoke test of
  `TrainerDependenciesFactory.createForTest()`'s fields.

No Java test exists for: `TargetCalculator`'s Double-DQN
select-live/evaluate-target combination in isolation from the constant-Q
setup above; `TrainerPendulum`'s per-step ordering (`## 6`) directly; the
bandit trainer/memory at all (`BanditActionValueMemory`,
`BanditActionValueTrainer`, `BanditTrainerDependencies` have **zero**
Java tests in this chapter); any plotting/factory class. These are all
good candidates for new Python behavioral tests per `CLAUDE.md`.

## 8. Plotting behavior

* **`ErrorBandPlotterNeuralBandit`** (bandit) -- one filtered error-band
  chart per measure in `{LOSS, VALUE_LEFT, VALUE_RIGHT}`, x-axis =
  "Episode" (really epoch index here), y-axis = measure description.
  Directly maps to the already-established
  `core/plotting_rl/error_band_moving_average.py` pattern (see chapter
  10's `error_band_plotter_bandit.py` for the exact idiom to follow:
  `plot_error_band_moving_average(y_data, title, x_label="Episode",
  n_windows=10, ax=..., color="black", filter=True)`).
* **`ErrorBandPlotterNeuralPendulum`** (pendulum training progress) --
  same mechanism, one chart per measure in `{RETURN, TIME, LOSS}`
  (`TrainerPlotter.plotTrainEvolution`), x-axis = "Episode", y-axis =
  measure name. `RETURN` = per-episode summed reward, `TIME` = episode
  duration in seconds (`nSteps*dt`) i.e. effectively "how long the
  pendulum stayed up", `LOSS` = the live network's `model.score()` at
  episode end.
* **Action-values-at-reference-state chart**
  (`TrainerPlotter.plottingActionValues00`) -- **3 lines on one chart**
  (not error-banded), x-axis = "Episode", y-axis = "Value", series =
  `ccw, n, cw` -- the live network's 3 raw Q-values read at the **fixed**
  probe state `(angle=0, angularSpeed=0)`, recorded once per episode
  (`RecorderTrainerPendulum.addRecord`). This is the chapter's key
  "is the agent learning that `N` (no torque) is the best action when
  already balanced" diagnostic.
* **Single-evaluation-trajectory charts**
  (`TrainerPlotter.plotTheta/plotTorque/plotSpd`) -- 3 separate charts
  (not combined), each x-axis = "Time (ms)" (note: **milliseconds**, not
  seconds, `MeasuresPendulumSimulationEnum.TIME_MS = time*1000`), y-axis
  = the named quantity in degrees (angle, angular speed) or Nm (torque),
  from the single `PendulumAgentEvaluator.evaluate(...)` run recorded
  every step. No legend (`showLegend=false` in
  `createChartCreatorForEvaluator`).
* **`PendulumAgentMemoryPlotter`** -- **2 heat maps** over a
  `N_COL_ROWS_HEAT_MAP=50` x 50 grid of `(theta in thetaSpace(50), spd in
  narrowSpdSpace(50))` -- note `narrowSpdSpace` is `[-angleSpeedMax/4,
  angleSpeedMax/4]`, a **quarter-width** window around 0, not the full
  speed range, so these heat maps zoom in on the near-equilibrium speed
  region. **x-axis = angular speed (deg/s)**, **y-axis = theta (deg)**
  (axis labels are the reverse of the data array's `[thetaIdx][spdIdx]`
  indexing, same convention as chapter 11's lunar heat maps). Series:
  1. **Torque** (labeled "Torque (Nm)" but actually the agent's **chosen
     action's torque value** at each cell, i.e.
     `agent.chooseActionNoExploration(state).torque()` -- effectively a
     discretized policy map showing which of the 3 torque levels the
     agent would apply at each `(theta, speed)`; legend shown.
  2. **Value** -- `max_a Q(s,a) * 100` at each cell (note the **x100**
     scale factor baked into the plotted values, presumably for visual
     range/readability given the raw unscaled Q-values are typically
     small) -- the learned value function; no legend.

  Both are genuinely useful diagnostics of the learned policy/value
  surface; translate as `matplotlib` `pcolormesh`/`imshow` + colorbar,
  x-label "Angular speed (deg/s)", y-label "Theta (deg)".
* **`RunnerPendulumSimulation`**'s inline plot -- one chart, x-axis =
  "Time (s)", 3 series: "Theta (deg)", "Theta. spd. (deg/s)", "Theta.
  max (deg)" (the last being a constant reference line at
  `angleMax` in degrees, shown alongside the trajectory as a visual fail
  threshold), from the fixed bang-bang-controller rollout (no learning
  involved).

All plotting depends only on the shared progress-measure/error-band
infrastructure (already ported, chapter-10-style) plus straightforward
matplotlib line/heat-map calls -- no chapter-12-specific shared plotting
infrastructure needs porting into `core` beyond what `## 4` already
covers (the heat-map creator itself is chapter-local matplotlib code,
same pattern as chapter 11's `PlotterHeatMapsAgent`).

## 9. Suggested Python files

Following `CLAUDE.md`'s structure and the patterns established by
chapters 10 (bandit-style trainer/recorder) and 11 (agent/memory/trainer
split, heat-map plotting):

```
src/chapters/ch12/
  __init__.py
  bandit/
    __init__.py
    environment_bandit_wrapper.py   # step(action) -> reward, wraps ch10 EnvironmentBandit
    bandit_action_value_memory.py   # tiny neural net (0 hidden layers, 1->2)
    bandit_trainer_dependencies.py
    bandit_trainer_parameters.py
    bandit_action_value_trainer.py
  inv_pendulum/
    __init__.py
    environment/
      __init__.py
      state_pendulum.py             # StatePendulum (+ VariablesPendulum folded in)
      pendulum_parameters.py
      action_pendulum.py            # Enum: CCW, N, CW (torque, arrow) -- preserve list order
      step_return_pendulum.py
      environment_pendulum.py
      start_state_suppliers.py      # the 6 StartStateSupplierEnum variants as functions/dataclass
    agent/
      __init__.py
      agent_parameters_pendulum.py
      action_and_its_value.py
      pendulum_scaler.py            # uses new core ScalerLinear
      agent_memory_pendulum.py      # the neural net wrapper (live/target-copyable)
      agent_pendulum.py
      pendulum_agent_evaluator.py
    trainer/
      __init__.py
      experience_pendulum.py
      replay_buffer.py              # MiniBatch collapses into plain list[ExperiencePendulum]
      target_calculator.py
      trainer_parameters_pendulum.py
      trainer_dependencies_pendulum.py
      trainer_pendulum.py
  factory/
    __init__.py
    hyper_parameters_pendulum.py
    pendulum_parameters_factory.py
    agent_parameters_factory.py
    trainer_parameters_factory.py
    trainer_dependencies_factory.py
    bandit_trainer_parameters_factory.py
    bandit_trainer_dependencies_factory.py
    mocked_train_data_factory.py    # test-support data, mirrors Java 1:1
  plotting/
    __init__.py
    measures_bandit_neural.py + measures_bandit_neural_enum.py
    bandit_neural_recorder.py
    error_band_plotter_bandit_neural.py   # thin wrapper, ch10-style
    measures_pendulum_simulation.py + measures_pendulum_simulation_enum.py
    measures_pendulum_training.py + measure_pendulum_enum.py
    recorder_pendulum_measure.py
    recorder_trainer_pendulum.py
    error_band_plotter_pendulum.py        # thin wrapper, ch10-style
    trainer_plotter.py                    # progress curves + eval trajectory + delegates to heat maps
    pendulum_agent_memory_plotter.py      # torque/value heat maps

src/core/nextlevelrl/neural/            # NEW -- see ## 4, decision needed first
  __init__.py
  dense_network.py                      # small feedforward net + Adam, fit()/predict()/copy()

src/core/gadget/math/
  scaler_linear.py                      # NEW, small, generic (see ## 4)

run/ch12/
  __init__.py
  runner_bandit_value_trainer.py
  runner_pendulum_simulation.py
  runner_pendulum_trainer.py
  # no runner_pendulum_animation.py -- animation out of scope, see ## 2

tests/chapters/ch12/
  __init__.py
  test_environment_pendulum.py
  test_state_pendulum.py
  test_start_state_supplier_enum.py     # consider tightening per ## 7's note
  test_pendulum_scaler.py
  test_agent_pendulum.py
  test_agent_memory_fitting.py          # or fold into test_agent_pendulum.py
  test_mini_batch.py                    # or drop if MiniBatch collapses to list, see above
  test_replay_buffer.py
  test_target_calculator.py
  test_trainer_dependencies.py
  test_trainer_pendulum.py              # NEW small end-to-end smoke test, see ## 7

tests/core/nextlevelrl/neural/
  test_dense_network.py                 # NEW, exercises the new core NN module directly

tests/core/gadget/math/
  test_scaler_linear.py                 # NEW, small
```

## 10. Risks and ambiguities

* **No neural-net implementation exists in the Python project at all**
  (see `## 4`). This is the dominant risk for this chapter: every other
  chapter's function approximation so far has been either tabular or a
  hand-rolled RBF network, so chapter 12 is a genuine "first of its
  kind" for the Python port. Recommend resolving the
  from-scratch-NumPy-MLP vs. add-a-dependency question explicitly (with
  the user, or by `core-converter` following the project's established
  minimal-dependency style) **before** `chapter-converter` starts on this
  chapter, since it affects nearly every file in the chapter. Given every
  shipped runner/factory config in this chapter actually uses
  `nHiddenLayers=0` (see `## 4`), a from-scratch implementation's
  hidden-layer path, while nice to have for parity, is not load-bearing
  for reproducing any runner or shipped test exactly -- only the
  0-hidden-layer (linear regression + Adam) path is.
* **`StartStateSupplierEnum`'s asymmetric-scaling bug** (`## 1`, `## 6`):
  ```java
  case RANDOM_FEASIBLE_ANGLE_ZERO_SPEED -> () -> StatePendulum.ofStart(
          RandUtil.doubleInInterval(-pp.angleMax()* K_ANGLE, pp.angleMax())* K_ANGLE, 0);
  ```
  parses as `doubleInInterval(-angleMax*K_ANGLE, angleMax) * K_ANGLE`
  (`K_ANGLE=0.1`) -- i.e. draw uniformly from `[-angleMax*0.1, angleMax]`
  (note the **upper bound is not scaled by K_ANGLE inside the call**),
  then multiply the whole draw by `0.1` again, giving an effective
  sampled range of `[-angleMax*0.01, angleMax*0.1]` -- asymmetric and an
  order of magnitude narrower on the negative side than the positive
  side. This almost certainly diverges from the evident intent (a
  symmetric `[-angleMax*K_ANGLE, angleMax*K_ANGLE]` range, exactly as the
  sibling `RANDOM_FEASIBLE_ANGLE_AND_SPEED` case correctly does for its
  angle draw). The same pattern recurs for **speed** in
  `RANDOM_FEASIBLE_ANGLE_AND_SPEED`:
  ```java
  RandUtil.doubleInInterval(-pp.angleSpeedMax()* K_SPD, pp.angleSpeedMax())* K_SPD
  ```
  (`K_SPD=0.2`), same bug shape. Only `RANDOM_FEASIBLE_ANGLE_ZERO_SPEED`
  (angle-only) and `RANDOM_FEASIBLE_ANGLE_AND_SPEED`'s **speed** term are
  affected; `RANDOM_FEASIBLE_ANGLE_AND_SPEED`'s **angle** term is
  correctly symmetric. Java is the reference implementation and this bug
  is live in the shipped `RunnerPendulumTrainer`/`RunnerPendulumAnimation`
  (`isRandomStart=true` in `FAIL_PEN_START_RANDOM` uses exactly this
  supplier). Per `CLAUDE.md`'s general instruction to report
  documentation/behavior inconsistencies and preserve observed Java
  behavior, **do not silently fix this** in translation -- flag it to the
  user/chapter-converter explicitly and get an explicit decision: (a)
  reproduce the asymmetric range literally (byte-for-byte behavioral
  match with Java, including the bug), or (b) implement the evidently
  intended symmetric range and document the deliberate deviation. Either
  is defensible; silently doing either without flagging it is not.
* **`TrainerDependenciesFactory.createForTrainerRunning`'s discarded
  `withMaxTime(20)`** (`## 1`, `## 6`): the exact same
  reproduce-literally-vs-fix-the-evident-bug choice applies here. If
  reproduced literally, `RunnerPendulumTrainer`'s Python port must use
  `maxTime=10` (not `20`) for its trained agent's episode length cap,
  differing from what a naive reading of the Java source (with the
  dangling `.withMaxTime(20)` call visible) would suggest, and differing
  from `RunnerPendulumAnimation`'s (bug-free) `maxTime=20`. Flag this
  explicitly rather than "fixing" it to `20` to match the apparent intent
  -- or fix it and document the deviation; either way, note the choice
  made so a book reader comparing Java and Python side-by-side isn't
  confused by an unexplained discrepancy.
* **Choice of RNG for the seeded bandit action selector** (`## 6`):
  Python's `random.Random(0)` is the natural analogue of Java's `new
  Random(0)`, but the two PRNGs are algorithmically different, so the
  exact 0/1 action sequence will **not** match Java bit-for-bit even with
  "the same seed" -- this is expected and fine (no prior chapter attempts
  cross-language PRNG bit-parity), just worth noting so nobody spends
  time trying to match exact sequences across languages.
* **`MiniBatch`/`Iterable` wrapper**: has no behavior beyond a plain
  list (`size`, `getStateList`, `contains`, iteration) -- per
  `CLAUDE.md`'s "avoid unnecessary Java-style wrapper classes", strongly
  consider collapsing it to a plain `list[ExperiencePendulum]` in Python
  (matching the same simplification already applied to `MultiStepResults`
  in chapters 6/11) with `get_state_list(batch)` as a free function if
  still useful, rather than porting a class.
* **`nHiddenLayers`/`nHiddenUnits` are effectively untested above 0
  hidden layers** in this entire chapter (`## 4`) -- if the Python
  from-scratch network implementation has any subtle bug in its
  multi-hidden-layer path, no existing Java test or runner would have
  caught the equivalent bug either, so there's no Java ground truth to
  validate a multi-hidden-layer Python implementation against beyond
  "does backprop work in general" (a reasonable thing to test directly
  and generically in `tests/core/nextlevelrl/neural/`, independent of
  this chapter's specific 0-hidden-layer usage).
* **`TrainerParameters.minMaxReward`** and
  **`PendulumParameters.rewardStep`** are both set by some factory
  methods but never read by any production code path found in this
  chapter (`## 2`) -- safe to keep as unused fields for structural parity
  with Java, or safe to drop if `chapter-converter` prefers a leaner
  Python dataclass; either is fine since neither affects observable
  behavior, but note that dropping them means factory methods need small
  signature adjustments (harmless, just worth being consistent about
  across the whole chapter rather than dropping ad hoc per class).
