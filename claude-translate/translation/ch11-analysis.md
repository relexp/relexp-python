# Chapter 11 Analysis (Java -> Python)

Analysis only. No Python or Java files were created or modified.

## 1. Chapter purpose

Chapter 11 implements an **actor-critic agent with n-step (multi-step)
advantage updates** for a 1-dimensional Lunar Lander problem: state is
`(position y, speed spd)`, action is a continuous thrust force clipped to
`[forceMin, forceMax]`. Both actor and critic are **radial-basis-function
(RBF) networks** (the same `RbfNetwork` introduced in chapter 9 and reused
in chapter 10):

* **Critic** -- one `RbfNetwork` estimating state value `V(s)`.
* **Actor** -- a **Gaussian policy** over the 1-D thrust action, represented
  as two `RbfNetwork`s: one for the mean, one for the log-std (log
  parameterization keeps std positive; `std = exp(logStd)`).

RL concepts demonstrated: continuous-action actor-critic with a Gaussian
policy, RBF function approximation for both actor and critic, **n-step
(multi-step) bootstrapped returns and advantage estimation** (generalizing
the 1-step TD(0)/one-step advantage actor-critic seen earlier), gradient
clipping (separately for mean-gradient, std-gradient, TD error, and
advantage), and the effect of the step-horizon hyperparameter `n` on
learning (explicitly explored by a dedicated runner/plot). The environment
is simple, deterministic Newtonian physics (no environment-level
randomness); all stochasticity comes from the Gaussian policy's sampled
action and from the random start-state supplier.

`docs/chapter-11.md` is unusually detailed and was found accurate against
the source for everything checked below -- no documentation/source
disagreements were found. One thing worth flagging that the doc already
notes: `domain.trainer.deprecated` (`TrainerLunarSingleStep`,
`MemoryUpdaterSingleStepTrainer`) is dead code -- not referenced by any
runner or by `TrainerLunarMultiStep` -- and should be **skipped** in
translation (consistent with how chapter 2's `deprecated` package was
handled).

## 2. Relevant Java files

### CHAPTER -- Environment (`chapters.ch11.domain.environment`)

* `core.EnvironmentLunar` (implements `EnvironmentI`) -- `step(state, action)`:
  `acc = acceleration(action)`, `speed = speed0 + acc*dt`, `y = y0 + speed*dt`.
  `acceleration(action)`: `force = clip(action, forceMin, forceMax)` (in kN,
  converted to N), `acc = (forceInNewton - m*g) / m`. Termination: `isLanded
  = y < ySurface`; `isToHighPosition = y > yMax`; `isTerminal = isLanded OR
  isToHighPosition`. Failure: `isFail = (isLanded AND isToHighSpeed(speed))
  OR isToHighPosition` (note: due to Java operator precedence `&&` binds
  tighter than `||`, so this is `(isLanded && isToHighSpeed) || isToHighPosition`
  -- i.e. flying too high is *always* a failure regardless of speed).
  `isToHighSpeed(speed) = abs(speed) > abs(spdLimitCrash)`.
  **Reward** = `rewardStep + (isFail ? rewardFail : 0) + (isSuccess ?
  rewardSuccess : 0)`, where `isSuccess = isLanded AND NOT isToHighSpeed` --
  note reward-step is *always* added, even on the terminal step, and it is
  possible (though not with default params, since `rewardFail`/`rewardSuccess`
  are mutually exclusive by construction) to reason about fail/success as
  independent boolean adds, not an if/else.
* `param.LunarParameters` -- record: `massLander, dt, g, forceMin, forceMax,
  ySurface, yMax, spdMax, spdLimitCrash, rewardFail, rewardSuccess,
  rewardStep`. Helpers: `ySpace(n)`/`spdSpace(n)` (evenly spaced lists over
  `[ySurface, yMax+TOL]` / `[-spdMax, spdMax+TOL]`, used for kernel grids and
  heat-map axes), `clippedForce(forceInNewton)`.
* `core.StateLunar` -- wraps `VariablesLunar(y, spd)`; factories
  `of(y,spd)`, `randomPosAndSpeed(ep)` (`y ~ U(ySurface,yMax)`, `spd ~
  U(-spdMax,spdMax)`), `randomPosAndZeroSpeed(ep)`, `zeroPosAndSpeed()`.
* `core.VariablesLunar` -- record `(y, spd)`.
* `core.StepReturnLunar` -- record `(stateNew, isFail, isTerminal, reward)`;
  `isNotTerminalAndNofStepsNotExceeded(counter)`.
* `core.RadialBasisAdapter` -- `asInput(state) = [y, spd]` (RBF input
  order is **position then speed**); `asYPos`/`asSpd` read kernel center
  coordinates back out (index 0 = y, index 1 = spd) for kernel-center
  plotting.
* `core.EnvironmentI` -- interface: `step(state, action)`, `getParameters()`.
* `startstate_suppliers.StartStateSupplierI` -- `getStartState()`.
* `startstate_suppliers.StartStateSupplierRandomAndClipped` -- draws
  `StateLunar.randomPosAndSpeed(ep)` then clips y and spd independently to
  caller-supplied `(min,max)` ranges. Used for training (clipped to
  `y=[yMax,yMax]` fixed at top, `spd=[-spdMax, -2]`, i.e. **always starts at
  max height with a downward speed between -spdMax and -2**) and for
  evaluation (same y range, `spd=[-spdMax, 0]`).
* `startstate_suppliers.StartStateSupplierRandomHeightZeroSpeed` -- random
  y, zero speed (used only by tests).

### CHAPTER -- Agent (`chapters.ch11.domain.agent`)

* `core.AgentLunar` -- bundles `AgentParameters, ActorMemoryLunar,
  CriticMemoryLunar, NormDistributionSampler, NormalDistributionGradientCalculator`.
  `chooseAction(state)`: sample from `N(mean, std)` read off the actor.
  `chooseActionNoExploration(state)`: sample with `std=0` (i.e. returns
  `mean` exactly, via the sampler with zero std). `fitCritic(data)`,
  `fitActor(dataMean, dataStd)` (asserts actor-mean and critic RBFs have the
  same kernel count first). `readCritic`, `readActor` (-> `MeanAndStd`).
  `gradientMeanAndLogStd(state, action)`: reads `MeanAndStd` (mean, `std`)
  and `MeanAndLogStd` (mean, `logStd`) from the actor, computes
  `gradMean = gradCalc.gradientMean(action, mean, std)` (denominator
  `max(std^2, SMALLEST_DENOM)`) and `gradLogStd =
  gradCalc.gradientLogStd(action, mean, logStd)` (denominator
  `max(exp(2*logStd), SMALLEST_DENOM)` -- algebraically identical to `std^2`
  since `std = exp(logStd)` by construction, so this is safe to translate as
  a single call using `std` for both, as the existing Python
  `NormalDistributionGradientCalculator.gradient(action, mean, std)` already
  does).
* `memory.ActorMemoryLunar` -- two `RbfNetwork`s (`memoryMean`,
  `memoryLogStd`), same kernel grid, **independent learning rates are not
  used** -- both use `trainerParameters.learningRateActor()`. `create(ap, tp,
  ep)` zero-initializes `memoryMean`'s weights (via `RbfNetwork.of`'s default
  zero weights) and sets **all** `memoryLogStd` weights to the constant
  `ap.initWeightLogStd()` (not zero) -- this is how the initial action std is
  set to a specific starting spread rather than `exp(0)=1`.
  `actorMeanAndStd(state)`: `(memoryMean.outPutListIn(in),
  exp(memoryLogStd.outPutListIn(in)))`. `actorMeanAndLogStd(state)`: raw
  `(mean, logStd)` pair, used only for the gradient-log-std computation.
  `fit(dataMean, dataStd)` is `@Deprecated` in Java (marked "slow", kept for
  compatibility) but is still the only fit path actually called by the
  trainer -- translate it normally, the deprecation is a Java-side note, not
  dead code.
* `memory.CriticMemoryLunar` -- one `RbfNetwork`, `read(state)`,
  `fit(data)`.
* `param.AgentParameters` -- record: `nKernelsY, nKernelsSpeed, gammas[2]
  (RBF kernel widths for y and spd dims), initWeightLogStd, gradMeanMax,
  gradStdMax, tdMax, advMax`. `clipAdvantage(adv)`, `clipTdError(err)` --
  both symmetric `[-max, max]` clips.

### CHAPTER -- Trainer (`chapters.ch11.domain.trainer`)

* `core.TrainerLunarMultiStep` -- the active trainer (see `## 6` for the
  full update-ordering detail). `train()` / `train(animation)`: for
  `nEpisodes`, roll out one episode (`EpisodeCreator`), compute n-step
  targets for every step of that episode at once (`MultiStepResultsGenerator`),
  then **fit critic and actor once per step of that same episode, in step
  order**, then record progress measures for the whole episode.
* `core.EpisodeCreator` -- `create()` (exploring, `agent.chooseAction`) /
  `createNotExploring()` (`agent.chooseActionNoExploration`, i.e. the
  Gaussian mean, used for evaluation). Loop: start from
  `startStateSupplier.getStartState()`, step until `isTerminal` or
  `nStepsMax` reached (`Counter`), appending one `ExperienceLunar` per step.
* `core.EpisodeInfo` -- read-only view over a `List<ExperienceLunar>`:
  `startExperience`, `endExperience`, `rewards`, `sumRewards`, `nSteps`,
  `forces(ep)`, `accelerations(env)`, `speeds`, `positions`, `times(dt)`,
  `experienceAtTime`, `rewardAtTime`, `stateNewAtTime`, `actionsApplied`.
* `core.ExperienceLunar` -- record `(state, action, stepReturn)`; derived
  `reward()`, `isTransitionToTerminal()`, `isTransitionToFail()`,
  `stateNew()`.
* `core.TrainerDependencies` -- bundles `agent, environment,
  trainerParameters, startStateSupplier, timer`; `startState()`, `getGamma()`,
  `getNofEpisodes()`.
* `param.TrainerParameters` -- record: `nStepsMax, nEpisodes, gamma,
  nStepsHorizon, learningRateCritic, learningRateActor, nFits`.
  `gammaPowN() = gamma ** nStepsHorizon`.
* `multisteps.MultiStepResultsGenerator` -- **the algorithmic core**, see
  `## 6`.
* `multisteps.MultiStepResult` / `MultiStepResults` -- per-step output
  record and its list wrapper (`nResults`, `add`, `experienceAtStep`,
  `isFutureOutsideOrTerminalAtStep`, `stateAtStep`, `actionAtStep`,
  `valueTarAtStep`, `advantageAtStep`, `tdErrorAtStep`). In Python this
  wrapper adds no value beyond a plain `list[MultiStepResult]` (same
  simplification already applied to chapter 6's `MultiStepResultsGrid`) --
  a `nResults()`-style method is trivially `len(...)`.
* `multisteps.ValueCalculatorLunar` -- thin wrapper over
  `core.foundation.gadget.training.ValueCalculator`'s free functions
  (`calculateManyStepsValue`, `calculateAdvantage`,
  `calculateTemporalDifferenceError`), already ported 1:1 as
  `src/core/gadget/training/value_calculator.py`. Also has
  `calcTemporalDifferenceErrorBestAction(experience)`: re-runs the
  environment step using the agent's greedy (no-exploration) action from
  `experience.state()`, then computes 1-step TD error for *that*
  counterfactual transition -- used only for a progress-measure diagnostic
  (`TD_BEST_ACTION`), not for training.
* `multisteps.TrainingDataCreator` -- turns one `MultiStepResult` (indexed
  by `step`) into `(dataCritic, dataMean, dataStd)` `TrainDataErr`s: `adv =
  agentParameters.clipAdvantage(msr.advantageAtStep(step))`; `grad =
  agent.gradientMeanAndLogStd(state, action).clip(gradMeanMax, gradStdMax)`;
  `dataMean += (in, grad.mean * adv)`, `dataStd += (in, grad.std * adv)`,
  `dataCritic += (in, adv)` (note: critic's target-*error* used for fitting
  is the **clipped advantage itself**, not a separately clipped TD error --
  see `## 6`).
* `deprecated.*` -- **dead code, do not translate** (see `## 1`).

### FACTORY (`chapters.ch11.factory`)

* `DependencyFactory.produce(ep, stepHorizon, nEpisodes)` -- the single
  entry point used by every runner. Wires `LunarAgentParamsFactory`,
  `TrainerParamsFactory.of(stepHorizon, nEpisodes)`, a zero-weight
  `AgentLunar`, `EnvironmentLunar.of(ep)`, and
  `StartStateSupplierRandomAndClipped.create(ep, (yMax,yMax), (-spdMax,-2))`
  (training start-state supplier, module constant `MAX_START_SPD = -2`).
* `LunarEnvParamsFactory.produceDefault()` -- `massLander=500, dt=0.2,
  g=1.62, forceMin=0, forceMax=2 (kN), ySurface=0, yMax=5, spdMax=5,
  spdLimitCrash=1, rewardFail=-100, rewardSuccess=100, rewardStep=-1`.
* `LunarAgentParamsFactory.newDefault(ep)` -- `REL_SIGMA=0.75,
  N_KERNELS_Y=6, N_KERNELS_SPD=6, INIT_WEIGHT_LOG_STD=0.25,
  GRAD_MEAN_MAX=0.1, GRAD_STD_MAX=0.01, TD_MAX=10, ADV_MAX=10`. Derives
  `sigmaY = REL_SIGMA*(yMax-ySurface)/(nKernelsY-1)`, `sigmaSpd =
  REL_SIGMA*(spdMax-(-spdMax))/(nKernelsSpd-1)`, `gamma(sigma) = 1/(2*sigma^2)`.
* `TrainerParamsFactory.newDefault()` -- `nStepsMax=100, nEpisodes=5000,
  gamma=0.99, nStepsHorizon=5, learningRateCritic=1e-2,
  learningRateActor=1e-2, nFits=1`. `of(stepHorizon, nEpisodes)` overrides
  those two fields on top of the default.
* `RbfMemoryFactory.createMemoryManyCenters(p, ep, learningRate)` -- builds
  an `RbfNetwork` over the full cross product of `ep.ySpace(nKernelsY) x
  ep.spdSpace(nKernelsSpeed)` (a regular 6x6 = 36-kernel grid by default),
  each kernel with `gammas = p.gammas()` (same two gammas for every
  kernel), `RbfNetwork.of(kernels, learningRate, nDim=2)`.
* `ProgressMeasuresFactory.getMeasures(experiences, msrs)` -- per-episode
  `ProgressMeasures`: `sumRewards, nSteps` from `EpisodeInfo`; averages
  (over all steps in the episode) of `|tdError|` (unclipped, via
  `calcTemporalDifferenceError`), `|tdErrorClipped|` (via
  `agentParameters.clipTdError`), `|tdBestAction|` (via
  `calcTemporalDifferenceErrorBestAction`), actor `std`, and
  `gradMean*advantage` (clipped gradient, using the **already-computed**
  `msrs.advantageAtStep(index)` -- note `gradMeanClipped` is populated with
  the *same* value as `gradMean` here, both from the clipped gradient; this
  matches Java exactly, not a translation bug to "fix"). If `msrs` is
  `None`/absent, `gradMean`/`gradMeanClipped` default to `0` for every
  experience (defensive branch, not exercised by any runner in this
  chapter since `msrs` is always available in the training loop).

### RUNNER (`src/run/java/ch11`)

See `## 3`.

### PLOTTING (`chapters.ch11.plotting`)

See `## 8`.

### Animation (`chapters.ch11.animation`) -- out of scope

`AnimationLunar`, `LunarParams`, `SoundsLunar` drive a live Swing
animation with sound. Per `CLAUDE.md` ("Animations are not required") and
the established pattern in chapters 4/6/10 (no Python animation runner was
created for those chapters' `*Animation` Java runners), **do not translate**
`chapters.ch11.animation` or `RunnerTrainerLunarAnimation`. The trainer's
`train(animation)` overload exists purely to support this; the Python
`train()` needs no animation parameter at all (or, if kept for API
symmetry with Java, it should be a no-op default with no real animation
class behind it).

### TEST (`src/test/java/chapters/ch11`)

See `## 7`.

## 3. Runnable examples

* **`RunnerTrainerLunarMultiStep`** (main end-to-end example) -- `ep =
  LunarEnvParamsFactory.produceDefault()`; `dependencies =
  DependencyFactory.produce(ep, STEP_HORIZON=5, N_EPISODES=10_000)`; trains;
  plots training-progress curves + heat maps (`LunarTrainerPlotter.plot`);
  evaluates failure rate over `N_EVALS=100` landings using a *different*
  start-state supplier (`spd in [-spdMax, 0]` instead of training's
  `[-spdMax,-2]`); saves/shows 3 fixed single-episode simulation plots at
  `(startHeight, startSpd)` = `(2,1), (5,-1), (5,-4)` via `AgentEvaluator`
  with a start-state supplier clipped to that single fixed point.
* **`RunnerStepHorizonEvaluator`** -- for `nSteps` in `1..20` (`N_MAX=20`,
  step 1), trains `N_EVALS_PER_N=10` independent agents for `N_EPISODES=5000`
  episodes each with that step horizon, records each run's *average* return
  over the whole training trajectory (`findAverage` of the `RETURN`
  progress-measure trajectory, i.e. mean return across **all 5000
  episodes**, not just the final ones), then plots average-return vs.
  step-horizon with error bars = `max-min` across the 10 repeats
  (`ChangingHorizonPlotter.plotNStepResults`).
* **`RunnerAccelerationVsActionPlotter`** -- pure physics visualization, no
  training: plots `EnvironmentLunar.acceleration(force)` for forces
  (**in Newtons**, `START=-1000` to `END=3000` step `100`, converted to kN
  before calling `acceleration`) -- useful standalone sanity check.
* **`RunnerKernelsPlotter`** -- builds a dependency bundle with
  `dummyValue=0` for step horizon/episodes (never trained), reads the
  critic's `RbfNetwork` kernel centers, scatter-plots `(spd, y)` center
  coordinates (x-axis = speed, y-axis = position) -- purely a diagnostic of
  the kernel grid layout, independent of training.
* **`RunnerTrainerLunarAnimation`** -- out of scope, see `## 2`.

## 4. Required core dependencies

All already translated in Python (`src/core`) and directly reusable with
no gaps for this chapter's math:

* `core/nextlevelrl/radial_basis/` (`RbfNetwork`, `Kernel`, `Kernels`,
  `Activations`, `Weights`, `WeightUpdater`, `TdErrorClipper`) -- `Kernel.of_gammas`
  and `Kernels.add_kernel`/`get_activation_of_single_input` cover
  `RbfMemoryFactory`'s regular-grid construction and
  `ActorMemoryLunar`/`CriticMemoryLunar`'s read/fit paths exactly.
* `core/nextlevelrl/gradient/` (`NormalDistributionGradientCalculator`,
  `GradientMeanAndLogStd`) -- `NormalDistributionGradientCalculator.gradient(action,
  mean, std)` already returns `(grad_mean, grad_log_std)` in one call using
  `std` for both denominators, which is mathematically identical to Java's
  two separate `gradientMean`/`gradientLogStd` calls (Java's
  `gradientLogStd` uses `exp(2*logStd)` as its denominator, which equals
  `std^2` given `std=exp(logStd)`) -- no chapter-local reimplementation
  needed, just call it once per `gradientMeanAndLogStd`-equivalent.
* `core/gadget/training/` (`TrainDataErr`, `value_calculator.py`'s
  `calculate_many_steps_value`, `calculate_advantage`,
  `calculate_temporal_difference_error`) -- direct match for
  `ValueCalculatorLunar`'s three formulas.
* `core/gadget/normal_distribution/normal_sampler.py`
  (`NormalSampler.of(mean, std).generate_sample()`) -- covers
  `NormDistributionSampler.sampleFromNormDistribution`; note the Python API
  shape differs slightly (`NormalSampler.of(mean, std_dev).generate_sample()`
  vs. Java's stateless `sampler.sampleFromNormDistribution(mean, std)`) but
  is behaviorally equivalent, including `std=0` returning exactly `mean`
  (`random.gauss(mean, 0) == mean`).
* `core/gadget/math/mean_and_std.py` (`MeanAndStd`) -- matches
  `actorMeanAndStd`'s return type; validates `std >= 0` (Java's has no such
  check, but this is a strictly-safer addition already accepted elsewhere
  in the port, not a behavior change since std is always `exp(...) >= 0`).
* `core/util/math_util.py` (`clip`, `discounted_sum`) -- `discounted_sum`
  is an exact match for `MyRewardListUtils.discountedSum`
  (0-indexed `sum(v[i] * gamma**i)`), used by `MultiStepResultsGenerator`.
* `core/gadget/cond/counter.py` (`Counter`) -- matches `EpisodeCreator`'s
  step-count loop guard (`Counter.of_max_count(n_steps_max)`,
  `is_exceeded()`).
* `core/plotting_rl/progress_plotting/` (`ProgressMeasures`,
  `ProgressMeasureEnum`, `RecorderProgressMeasures`) -- already carries all
  the fields chapter 11 needs (`sum_rewards, n_steps, td_error,
  td_error_clipped, grad_mean, grad_mean_clipped, std_actor,
  td_best_action`) and the corresponding enum members
  (`RETURN, STD_ACTOR, TD_BEST_ACTION, GRADIENT_ACTOR_MEAN`, etc.) -- no
  additions needed here.
* `core/plotting_rl/error_band_moving_average.py` -- the established
  matplotlib substitute for `PlotterProgressMeasures`/`ChartSaver` (see
  `## 8`).

### Missing / needs chapter-local addition

* **`MeanAndLogStd`** (Java: `core.foundation.gadget.math.MeanAndLogStd`,
  a plain `(mean, logStd)` record) has **no Python equivalent yet**. It is
  used only internally by `ActorMemoryLunar.actorMeanAndLogStd` to carry
  the raw log-std reading into `AgentLunar.gradientMeanAndLogStd`. Since the
  existing Python `NormalDistributionGradientCalculator.gradient(action,
  mean, std)` takes `std` directly (not `logStd`) and is already proven
  equivalent (see `## 4` above), **a distinct `MeanAndLogStd` type is not
  actually needed** in the Python port -- `actor_mean_and_std` alone
  suffices for both the sampling path and the gradient path. This is a
  simplification opportunity, not a missing-core-dependency risk; flagging
  it so the chapter-converter doesn't feel obligated to port a type that
  has no remaining purpose once `NormalDistributionGradientCalculator.gradient`
  is used as a single call.
* **No RBF-kernel-grid heat-map / 3-D plotting core exists in Python**
  (`core.plotting_core.plotting_3d.HeatMapChartCreator` has no analogue) --
  this is expected and consistent with other chapters; translate via
  `matplotlib` (`imshow`/`pcolormesh`) directly in a chapter-local plotting
  module rather than adding a generic core heat-map creator (see `## 8`).
* Java-only, no Python equivalent needed: `core.animation.*` (Swing/sound,
  out of scope, see `## 2`), `core.plotting_core.*` /
  `core.foundation.config.*` (`PathAndFile`, `PlotConfig`,
  `ConfigFactory.pathPicsConfig()`) -- the established Python pattern (see
  chapter 10) is `plt.show()` from interactive runners with no on-disk
  path-configuration layer; do not port a `PathAndFile`/`PlotConfig`
  equivalent.

## 5. Architecture / dependency flow

```
run (RunnerTrainerLunarMultiStep, src/run/java/ch11)
  -> factory.DependencyFactory
     -> factory.LunarEnvParamsFactory / LunarAgentParamsFactory / TrainerParamsFactory
     -> domain.agent.core.AgentLunar.zeroWeights (RbfMemoryFactory -> core.nextlevelrl.radial_basis.RbfNetwork)
     -> domain.environment.core.EnvironmentLunar
  -> domain.trainer.core.TrainerLunarMultiStep.train()
     -> domain.trainer.core.EpisodeCreator (rolls out one episode)
     -> domain.trainer.multisteps.MultiStepResultsGenerator (n-step targets, advantage, TD error)
     -> domain.trainer.multisteps.TrainingDataCreator (gradient-weighted TrainDataErr)
     -> AgentLunar.fitCritic / fitActor (RbfNetwork.fitFromErrors)
     -> factory.ProgressMeasuresFactory -> core.plotting_rl RecorderProgressMeasures
  -> plotting.LunarTrainerPlotter / plotting.AgentEvaluator
     -> core.plotting_rl / matplotlib (Python: replaces core.plotting_core/ChartSaver)
```

Suggested Python mirror of the same flow (see `## 9`).

## 6. Behavior that must be preserved

* **State vs. next state**: `ExperienceLunar.state` is the state the action
  was taken *from*; `ExperienceLunar.stateNew()` (via `stepReturn.stateNew`)
  is the state stepped *into*. `MultiStepResultsGenerator` reads the
  **future** state for bootstrapping as `stateNewAtTime(idxEnd - 1)` --
  i.e. the state *after* the last reward-contributing step, not
  `stateAtTime(idxEnd)`. This off-by-one is intentional (see the class
  Javadoc) and must be preserved exactly.
* **Reward timing**: reward for stepping into a terminal state (landing or
  crashing) is **included** in the n-step reward sum, but the *value* of a
  terminal `stateFuture` is never queried (the future-state Optional is
  `empty()` whenever the n-step window runs past the end of the episode,
  which is exactly correlated with, but not literally checked against,
  terminality -- specifically it's "index past the last experience", which
  always coincides with hitting a terminal step at or before that horizon
  since episodes stop on `isTerminal`).
* **Update ordering** (`TrainerLunarMultiStep.train()`): per episode,
  **first** generate the entire episode's experiences, **then** generate
  ALL n-step results for every step of that episode using the
  **pre-update** agent (both actor and critic reads happen once, before any
  fitting for this episode begins), **then** loop over steps `0..nSteps-1`
  **in order**, and for **each step** fit critic then fit actor
  immediately (i.e. step 1's critic/actor fit uses a critic that step 0
  already updated -- fits happen incrementally within the episode, but all
  targets/advantages were computed up-front from the pre-episode agent
  state). This is a critical ordering detail: it is *not* "compute all
  targets fresh at each step" nor "batch-fit the whole episode at once".
* **Critic's fit target is the clipped advantage, not the value target or a
  separately-computed TD error.** `TrainingDataCreator.create` calls
  `agent.fitCritic(data.dataCritic())` where `dataCritic`'s error at each
  input is `adv = agentParameters.clipAdvantage(msr.advantageAtStep(step))`
  -- i.e. critic and actor are fit from the exact same clipped-advantage
  scalar (critic's own `TrainDataErr` uses it as a raw target-error,
  actor's mean/std `TrainDataErr`s use it multiplied by the (separately)
  clipped policy gradient). `RbfNetwork.fit_from_errors` treats its input
  as an already-computed error to subtract via gradient descent, so this
  "advantage-as-critic-error" pattern (rather than `value_target -
  V(s)`) must be preserved as-is; do not "fix" it to use a fresh
  `value_target - readCritic(state)`.
* **n-step return formula**: `G(k:k+n) = sum_{i=0}^{n-1} gamma^i *
  R(k+i) + gamma^n * V(S(k+n))` when `k+n` is still inside the episode;
  otherwise (window runs past the episode end) it is just the discounted
  reward sum with **no bootstrap term** (`stateFut` is `Optional.empty()`,
  `valueTarget = rewardSum` directly, no `+ gamma^n * V(...)`). The rewards
  summed are `experiences[time .. min(time+n-1, nExperiences-1)]`
  (inclusive), i.e. `getRewards` clips the reward window to the episode
  length even when the horizon extends past it -- the shorter (available)
  reward list is still discounted correctly since `discounted_sum` only
  discounts by array position, not by a nominal horizon length.
* **Advantage** = `value_target - readCritic(state_at_step)` -- i.e.
  advantage always uses the *current* critic's estimate of the state the
  step started from (not the state at `idxEnd`), and it is a **fresh
  critic read at data-creation time** for the advantage baseline (separate
  from the `valueOfTakingAction` critic read used to construct
  `valueTarget` for the *future* state).
* **1-step TD error** (a *diagnostic*, not used for any weight update) =
  `reward + gamma * V(s') - V(s)`, with `V(s') = 0` if the transition was
  terminal (this uses `dependencies.getGamma()` -- the *plain* 1-step
  gamma, **not** `gammaPowN()`). `calcTemporalDifferenceErrorBestAction`
  re-runs the environment (not the recorded transition) using the greedy
  action from the same starting state to get an alternate 1-step TD error
  purely for progress reporting.
* **Learning rate / discount factor**: `gamma=0.99` (1-step), `nStepsHorizon`
  the swept/varied hyperparameter (5 by default; runner sweeps 1..20),
  `learningRateActor = learningRateCritic = 1e-2`, `nFits=1` (a single
  gradient-descent pass per `fitCritic`/`fitActor` call -- **not** an
  inner-loop of many epochs, unlike some other chapters' tests which use a
  larger `nFits` for convergence testing).
* **Exploration behavior**: training always explores (`chooseAction`,
  samples `N(mean,std)`); evaluation/simulation always uses
  `chooseActionNoExploration` (deterministic mean action, `std` forced to
  `0` when sampling -- so it's still routed through the sampler, just with
  zero variance, not a separate code path that skips sampling entirely).
* **Random-number handling**: `StartStateSupplierRandomAndClipped` draws
  from `StateLunar.randomPosAndSpeed` (uniform in both dims) then clips
  independently per-dimension to the supplier's configured range -- this is
  **draw-then-clip**, not a uniform draw directly over the clipped range
  (matters because clipping a uniform draw produces point masses at the
  boundaries whenever the clip range is narrower than the underlying
  `[ySurface,yMax]`/`[-spdMax,spdMax]` range, e.g. training's y range is
  `[yMax,yMax]` -- a **degenerate single point**, so `randomPosAndSpeed`'s y
  draw is discarded entirely and always clips to exactly `yMax`). No seeding
  anywhere in this chapter's Java code (matches Python's unseeded
  `NormalSampler`/`random.uniform` usage elsewhere in the port).
* **Episode reset / terminal conditions**: episode ends when
  `isTerminal` (landed or flew too high) **or** `nStepsMax` steps reached
  (`Counter`, default 100); there is no separate "reset" step -- each
  `EpisodeCreator.create()` call starts fresh from
  `dependencies.startState()` (i.e. a fresh draw from the start-state
  supplier every episode, not a fixed or incrementing seed).
* **Kernel input ordering**: `RadialBasisAdapter.asInput(state) = [y,
  spd]` -- position first, speed second -- consistently used by both actor
  and critic memories and by `RbfMemoryFactory`'s kernel-grid construction
  (`ySpace` outer loop, `spdSpace` inner loop in `createMemoryManyCenters`).
  Any Python reimplementation must keep this order, since
  `ActorMemoryLunar`'s and `CriticMemoryLunar`'s kernel grids are built
  independently from the same `(ySpace, spdSpace)` cross product and would
  silently mismatch if the axis order flips in only one place.

## 7. Existing Java tests

`src/test/java/chapters/ch11/`:

* `TestEnvironment` -- not-terminal/not-fail step; landing-success step
  (reward = `rewardSuccess + rewardStep`); landing-with-excess-speed
  failure (reward = `rewardFail + rewardStep`); hovering with
  `force = mass*g` produces exactly zero net acceleration (`spd` unchanged);
  force clipping above `forceMax` has no additional effect vs. exactly
  `forceMax`.
* `TestAgent` -- zero-weight critic reads `0.0` everywhere; gradient sign
  checks (`action == mean` -> `gradMean=0`, `gradStd = -1`; `action >
  mean` -> both gradients positive; `action < mean` -> `gradMean<0`,
  `gradStd>0`); `chooseAction` stays within `3*std` of `0` for a
  zero-weight actor; fitting actor toward a negative/positive advantage-
  weighted target moves the mean action down/up respectively; fitting
  critic increases the value at the fitted state and leaves a *different*
  state's value unaffected (RBF locality).
* `TestAgentActorMemory` -- zero-`initWeightLogStd` gives `std` exactly
  `exp(0)=1` at every random state pre-training (and `logStd=0`); non-zero
  `initWeightLogStd` gives every state a positive `logStd` bounded above by
  `5x` the init value (RBF activation sum can exceed 1 kernel's worth of
  weight since normalization doesn't cap contribution below 1); fitting
  both `dataMean`/`dataStd` toward the same positive-signed gradient
  increases both mean and std at the fitted state; `GradientMeanAndLogStd.clip`
  clamps mean/std independently to `+-max`.
* `TestAgentCriticMemory` -- kernel-count-sized weight vector; zero-weight
  critic reads `0.0` everywhere; fitting one state converges its value
  toward target within tolerance; fitting two states with different y (or
  different spd) each converges independently to their own target;
  repeated fitting toward a single target from many random states
  eventually pulls even two specific probe states close to that target
  (RBF generalization test).
* `TestEpisodeCreator` -- an **untrained** (zero-weight) agent, started
  from `StartStateSupplierRandomHeightZeroSpeed`, always ends its episode
  in a failed transition (asserts the environment/agent wiring drives a
  zero-thrust-ish agent to crash, not land) -- a good smoke/regression test
  for episode rollout + environment physics interaction.
* `TestMeanStd` -- `MeanAndStd.of` construction/equality;
  `GradientMeanAndLogStd.clip` behavior (duplicate of a case in
  `TestAgentActorMemory`, both should translate to the same assertions
  against the shared core types).
* `TestMultiStepResultsGenerator` -- **the most important test file for
  chapter 11's core algorithm.** Uses a fixed, hand-constructed 5- or
  6-experience reward sequence (`[1,0,1,1,1]`-terminal-at-5, or
  `[0,0,0,0,0,-100]`-terminal-at-6) and a zero-weight (or fitted-to-a-known-
  constant) critic to verify exact `valueTarget`/`advantage`/`isFutureOutsideOrTerminal`
  numbers for step horizons 1, 3, and 5, at gamma 1.0 and gamma 0.5 --
  these are the ground-truth numeric cases the Python
  `MultiStepResultsGenerator` translation must reproduce exactly (not just
  "structurally", but to the literal expected values in the `@CsvSource`
  tables). This is the highest-value test file to port faithfully,
  including its inline comments explaining each expected number's
  derivation.

No test directly exercises `TrainerLunarMultiStep.train()` end-to-end,
`ProgressMeasuresFactory`, `TrainingDataCreator`, or any of the plotting/
factory classes -- those would benefit from small new Python tests per
`CLAUDE.md`'s "add small behavioral tests when useful" guidance (e.g. a
short smoke run of `train()` over a handful of episodes verifying the
recorder fills up and return trends upward with more episodes on a trivial
config, plus a direct unit test of `TrainingDataCreator.create` against a
hand-computed `MultiStepResult`).

## 8. Plotting behavior

* **`LunarTrainerPlotter`** -- training-progress curves: 4 line charts
  (episode index on x-axis) for `RETURN`, `STD_ACTOR`, `TD_BEST_ACTION`,
  `GRADIENT_ACTOR_MEAN` (delegates to the shared
  `PlotterProgressMeasures`/`ProgressMeasureEnum` machinery, whose Python
  equivalent is `core/plotting_rl/error_band_moving_average.py` +
  `RecorderProgressMeasures.trajectory(measure)`, following the chapter 10
  cannon pattern exactly -- one filtered/moving-average chart per measure).
  Then delegates to `PlotterHeatMapsAgent` for 3 heat maps.
* **`PlotterHeatMapsAgent`** -- three 2-D heat maps, all over a
  `N_COL_ROWS_HEAT_MAP=50` x 50 grid of `(y in ySpace(50), spd in
  spdSpace(50))`: **x-axis = speed (m/s)**, **y-axis = position (m)** (note
  the axis labeling is the *reverse* of the data-array indexing --
  `data[yi][spdi]`, but chart x/y are speed/position). Series:
  1. **Force** -- `agent.readActor(s).mean()` (the actor's expected/mean
     thrust force at each `(y,spd)` cell).
  2. **Acceleration** -- `env.acceleration(actor's mean force)` at each
     cell (physics-transformed version of the force map).
  3. **Value** -- `agent.readCritic(s)` at each cell (the critic's learned
     value function over the state space).

  These are genuinely useful diagnostic plots showing what the trained
  policy/value function look like across the whole `(position, speed)`
  state space; translate as `matplotlib` `pcolormesh`/`imshow` with a
  colorbar, x-label "Speed (m/s)", y-label "Position (m)", one figure per
  series (or a 1x3 subplot grid), titled Force/Acceleration/Value
  respectively.
* **`AgentEvaluator`**:
  * `fractionFails(nEvals)` -- not a plot; runs `nEvals` non-exploring
    episodes from a given start-state supplier, returns the fraction whose
    final experience was a failed transition. Numeric result only (logged
    in the runner).
  * `plotAndSavePicFromSimulation` -- a single simulated episode's 3 lines
    over time: **x-axis = time (s)**, series = Acceleration (m/s^2), Speed
    (m/s), Position (m) -- all on one shared y-axis/chart (no per-series
    axis scaling, so magnitudes should be compatible visually -- acc is
    O(1), speed is O(1-5), position is O(0-5), which is why they were
    plotted together in the Java version). Colors black/gray/light-gray in
    Java (any distinguishing style is fine in the Python port; the
    important content is the 3 named series over a shared time axis).
* **`ChangingHorizonPlotter.plotNStepResults`** -- **x-axis = "N - Step
  horizon"** (`nStepsList`, integers 1..20), **y-axis = "Average return"**.
  One scatter series (no line), with an error bar per point equal to
  `max(repeats) - min(repeats)` (a range bar, not a symmetric +/- half-range
  -- i.e. Java's `XYSeries.addSeries` third array is used directly as the
  Y-error magnitude, meaning in XChart this would typically render as a
  symmetric error of that magnitude around the mean; when porting to
  matplotlib's `errorbar`, decide whether to halve it for a visually
  centered range or keep it as the full magnitude to match Java's literal
  behavior -- flag this ambiguity for the chapter-converter, see `## 10`).
  No legend (single unlabeled series in Java). This is the chapter's
  central "effect of step horizon" figure.
* **`RunnerAccelerationVsActionPlotter`** (inline in the runner, no
  separate plotting class) -- x-axis = force (N, `-1000..3000` step `100`),
  y-axis = acceleration (m/s^2); a simple physics sanity-check line plot,
  independent of any agent/training.
* **`RunnerKernelsPlotter`** (inline) -- scatter of kernel center
  positions: x-axis = speed (m/s), y-axis = position (m) -- shows the
  regular 6x6 grid layout used by the critic's (and, since actor/critic
  share the same grid construction, also the actor's) RBF kernels.

All plotting depends only on the shared progress-measure/error-band
infrastructure (already ported) plus straightforward matplotlib line/
scatter/heat-map calls -- no chapter-11-specific shared plotting
infrastructure needs porting into `core`.

## 9. Suggested Python files

Following `CLAUDE.md`'s structure and the naming conventions already
established by chapters 6 (multi-step) and 10 (Gaussian policy actor
memory):

```
src/chapters/ch11/
  __init__.py
  domain/
    __init__.py
    environment/
      __init__.py
      state_lunar.py            # StateLunar (+ VariablesLunar folded in as a plain tuple/dataclass field)
      lunar_parameters.py        # LunarParameters (env physical/reward constants)
      step_return_lunar.py       # StepReturnLunar
      environment_lunar.py       # EnvironmentLunar
      radial_basis_adapter.py    # asInput / asYPos / asSpd (module functions)
      start_state_suppliers.py   # StartStateSupplierRandomAndClipped, ...RandomHeightZeroSpeed
    agent/
      __init__.py
      agent_parameters_lunar.py  # AgentParameters
      actor_memory_lunar.py
      critic_memory_lunar.py
      agent_lunar.py
    trainer/
      __init__.py
      experience_lunar.py
      episode_info.py
      episode_creator.py
      trainer_dependencies_lunar.py
      trainer_parameters_lunar.py
      multi_step_result.py             # MultiStepResult (dataclass); plain list, no wrapper class
      multi_step_results_generator.py
      value_calculator_lunar.py
      training_data_creator.py
      trainer_lunar_multi_step.py
  factory/
    __init__.py
    dependency_factory.py
    lunar_env_params_factory.py
    lunar_agent_params_factory.py
    trainer_params_factory.py
    rbf_memory_factory.py
    progress_measures_factory.py
  plotting/
    __init__.py
    lunar_trainer_plotter.py     # progress curves + delegates to heat maps
    heat_maps_agent_plotter.py   # force / acceleration / value heat maps
    agent_evaluator.py           # fraction_fails + single-simulation plot
    changing_horizon_plotter.py

run/ch11/
  __init__.py
  runner_trainer_lunar_multi_step.py
  runner_step_horizon_evaluator.py
  runner_acceleration_vs_action_plotter.py
  runner_kernels_plotter.py
  # no runner_trainer_lunar_animation.py -- animation out of scope

tests/chapters/ch11/
  __init__.py
  test_environment_lunar.py
  test_agent_lunar.py
  test_agent_actor_memory.py
  test_agent_critic_memory.py
  test_episode_creator.py
  test_multi_step_results_generator.py   # highest priority: port the CsvSource tables exactly
  # TestMeanStd's cases fold into test_agent_actor_memory / shared core MeanAndStd/GradientMeanAndLogStd tests
```

No new `src/core/` files are required for this chapter (see `## 4`) beyond
possibly extending `error_band_moving_average.py`'s call sites, which
already generalize.

## 10. Risks and ambiguities

* **Error-bar semantics in `ChangingHorizonPlotter`**: Java's
  `XYSeries.addSeries(x, y, errArray)` passes `max-min` directly as the
  error magnitude to XChart, whose default rendering draws a symmetric
  error bar of that magnitude in each direction around the point (i.e. a
  bar of total height `2*(max-min)`, not `max-min`). When porting to
  matplotlib's `errorbar(yerr=...)`, using the same raw `max-min` value
  will double the *visual* implied range compared to using `(max-min)/2`.
  Decide explicitly (and document the choice) whether to replicate XChart's
  literal magnitude-as-symmetric-error convention or normalize to a more
  standard "half-range" symmetric error bar; either is defensible, but the
  chapter-converter should pick one and note it, since this doesn't affect
  training correctness, only the plotted error-bar width.
* **`MeanAndLogStd` vs. reusing `std`**: as noted in `## 4`, translating
  `AgentLunar.gradientMeanAndLogStd` can safely collapse to a single call
  to the existing `NormalDistributionGradientCalculator.gradient(action,
  mean, std)` without introducing a Python `MeanAndLogStd` type at all.
  Confirm this simplification doesn't break anything downstream (nothing
  in the chapter reads a *raw* `logStd` value anywhere except inside that
  one gradient computation), and prefer it over a literal `MeanAndLogStd`
  port per `CLAUDE.md`'s "avoid unnecessary Java-style... wrapper classes"
  guidance.
* **`TrainingDataCreator`'s critic error semantics** (see `## 6`): the
  critic is fit using the clipped *advantage* as its error signal, not a
  fresh `value_target - V(s)` recomputation. This is easy to "fix" by
  accident during translation (it looks unusual/possibly-buggy at first
  read) -- but since `advantage = value_target - V(s)` was already computed
  with the same critic snapshot used for `TrainingDataCreator.create`
  (both happen within the same step of the fit loop before that step's
  critic update), the two *should* be numerically identical for the critic
  update at least at the exact step-processing instant -- **do not
  "clean this up"**; preserve the literal `adv` reuse in the translation,
  since it is exactly what `TestMultiStepResultsGenerator`'s expected
  numbers assume and what a faithful port must reproduce.
* **`RunnerKernelsPlotter`'s "dummy" dependency construction**
  (`DependencyFactory.produce(ep, 0, 0)`) constructs a full
  `TrainerDependencies` with `stepHorizon=0, nEpisodes=0` purely to get at
  the zero-weight critic's RBF kernel grid -- `TrainerParameters.gammaPowN()`
  would compute `gamma**0 = 1` harmlessly here since training never runs,
  but a Python translation should not be tempted to "clean up" this runner
  into directly constructing an `RbfNetwork` via `RbfMemoryFactory` instead
  of going through the full dependency factory -- either is behaviorally
  fine (the kernel grid is identical either way), but matching the Java
  runner's actual code path is simpler to keep in sync and less surprising
  to a reader comparing the two side by side.
* **Reward-timing edge case**: `calculateReward`'s `isSuccess`/`isFail`
  booleans are computed independently (not via `if/elif`), and both add
  independently to `rewardStep`. With default parameters they are mutually
  exclusive by construction (`isSuccess` requires `NOT isToHighSpeed`,
  `isFail`'s speed clause requires `isToHighSpeed`), *except* the
  `isToHighPosition` branch of `isFail` is **independent of speed** -- so
  it is theoretically possible (not with default `yMax=5` reachable purely
  by falling, but worth being aware of if parameters change) for
  `isToHighPosition` to fire without `isLanded`, giving `isFail=true,
  isSuccess=false` -- reward = `rewardStep + rewardFail` only, which is
  already what the current formula produces; no discrepancy, just worth
  the translator double-checking the boolean independence is preserved
  literally (`isFail`/`isSuccess` as two separate additive terms) rather
  than collapsed into an if/elif/else that could silently reorder priority
  if parameters ever change.
* **Chapter 12 reuses `core.nextlevelrl.gradient`** (per `docs/chapter-11.md`)
  for its own (inverted pendulum) actor-critic -- when translating chapter
  11's actor-memory/gradient code, keep everything **generic and reusable**
  at the `core` layer (already true; no chapter-11-specific logic leaked
  into `core.nextlevelrl.gradient` in Java, and none should leak into the
  Python `src/core` equivalents either) so chapter 12's later translation
  can reuse it without chapter-11-specific assumptions.
