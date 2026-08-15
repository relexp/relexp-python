# Chapter 10 Analysis (Java -> Python)

Analysis only. No Python or Java files were created or modified.

## 1. Chapter purpose

Chapter 10 introduces **policy-gradient learning** through two independent,
self-contained one-step ("contextual bandit"-style, single-timestep-per-episode)
scenarios that share no chapter-local domain code with each other:

* **Bandit** -- a two-armed bandit with a discrete `LEFT`/`RIGHT` action. The
  policy is a **softmax over two memory parameters** (`z_array`); the agent
  samples an action from that distribution, observes a Bernoulli coin-toss
  reward, and updates memory with the discrete-action policy-gradient rule
  `theta <- theta + alpha * G(t) * grad_log(pi(a|s,theta))`, where
  `grad_log` for a softmax is the one-hot action vector minus the
  probability vector.
* **Cannon** -- a continuous-action problem: choosing a firing angle (radians)
  to hit a fixed target distance. The policy is a **Gaussian** over the
  angle, parameterized as `(zMean, zStd)` in memory with
  `(mean, std) = (zMean, exp(zStd))` (log-std parameterization keeps std
  positive and numerically stable). Updated with the continuous-action
  policy-gradient rule, a **moving-average return baseline** to reduce
  variance, a **decaying learning rate**, and **gradient clipping**.

RL concepts demonstrated: single-step (bandit-style) policy-gradient
learning, softmax policies for discrete actions, Gaussian policies for
continuous actions, gradient-of-log-policy computation for both action
types, variance reduction via a running baseline, gradient clipping for
training stability, and learning-rate decay. There is no multi-step episode,
no discounting beyond a single reward (`G(t)` is just the immediate reward
since every episode is exactly one step), and no state at all (neither
scenario's environment takes a state -- `step(action)` is the entire
interface).

`docs/chapter-10.md` is detailed and accurate against the source for
everything checked below, and itself documents two Java inconsistencies
(both independently confirmed against source in section 6): dead
chapter-11 imports/leftover code in `RunnerTrainerCannonAnimation`, and
`RunnerCannonDistancePlotter` saving its chart under
`ConfigFactory.pathPicsConfig().ch11()` instead of `.ch10()`. No further
documentation/source disagreements were found.

## 2. Relevant Java files

### CHAPTER -- Bandit domain (`chapters.ch10.bandit.domain`)

* `agent.AgentBandit` -- `chooseAction()` draws `U(0,1)` and compares to
  `actionProbabilities()[0]` (prob of LEFT) to pick LEFT/RIGHT.
  `actionProbabilities()` = `SoftMax.softmax(memory.getMemoryParameters())`.
  `updateMemory(learningRate, returnAtT, gradLog)` adds
  `gradLog * (learningRate * returnAtT)` to memory.
* `agent.MemoryBandit` -- wraps a mutable `double[] z_array` (size 2);
  `add(dz)` element-wise adds (length-checked).
* `agent.AgentParametersBandit` -- record holding `z_array_init`.
* `environment.EnvironmentBandit` -- `step(action)`: samples a coin toss
  with `probCoinLeftArm` for LEFT or `1-probCoinLeftArm` for RIGHT; reward
  is `rewardCoin` if a coin was won, else `0.0`.
* `environment.ActionBandit` -- enum `LEFT(0)`, `RIGHT(1)`.
* `environment.EnvironmentParametersBandit` -- record `(probCoinLeftArm,
  rewardCoin)`, derived `probCoinRightArm() = 1 - probCoinLeftArm`.
* `environment.StepReturnBandit` -- record `(reward, isCoin)`.
* `trainer.EpisodeGeneratorBandit` -- one episode = **exactly one**
  `ExperienceBandit` (choose action, step environment).
* `trainer.ExperienceBandit` -- record `(action, stepReturn)`.
* `trainer.GradLogCalculatorDiscreteActions` -- `grad_log(z_i) = onehot(i) -
  softmax(z_i)`, i.e. `oh - probArray` where `oh` is the one-hot vector at
  the taken action's index.
* `trainer.RecorderBandit` -- accumulates `MeasuresBandit` per step;
  `trajectory(measureEnum)` maps to a `List<Double>`.
* `trainer.TrainerBandit` -- the episode loop: for each of `nEpisodes`
  episodes, generate the (single-experience) episode, compute
  `returnAtT = reward` (asserts `t == 0` -- **only single-step episodes are
  supported**, not a general multi-step trainer), compute action
  probabilities and grad-log **using the memory as it stood before this
  update** (probs/gradLog are computed once per step from
  `d.actionProbabilities()`/`d.calculateGradLog(...)`, both queried before
  `updateAgentMemory`), update memory, then record measures. Accepts an
  optional `AnimationBandit` for a live view (no-op `AnimationBandit.empty()`
  otherwise).
* `trainer.TrainerDependenciesBandit` -- record bundling agent,
  environment, `TrainerParametersBandit`; convenience delegating methods.
* `trainer.TrainerParametersBandit` -- record `(nEpisodes, learningRate)`.

### CHAPTER -- Cannon domain (`chapters.ch10.cannon.domain`)

* `agent.AgentCannon` -- `chooseAction()` samples
  `NormDistributionSampler.sampleFromNormDistribution(mean, std)`.
  `updateMemory(learningRate, returnAtT, gradLog)`: clips `gradLog` to
  `(gradzMeanMax, gradzStdMax)` via `GradientMeanAndLogStd.clip`, adds
  `gradClipped * (learningRate * returnAtT)` to memory via
  `MemoryCannon.add`, then **clips the resulting memory** to
  `(meanAndStdMin, meanAndStdMax)` via `MemoryCannon.clip()`. Order matters:
  gradient clip -> memory update -> memory-value clip, every call.
* `agent.MemoryCannon` -- stores `MeanAndStdMemoryParameters(zMean, zStd)`;
  `mean() = zMean`, `std() = exp(zStd)` (log-std parameterization).
  `add(gradLog, alphaG)`: `zMean += gradLog.mean()*alphaG`,
  `zStd += gradLog.std()*alphaG`. `clip()`: clips `zMean` to
  `[meanAndStdMin.mean, meanAndStdMax.mean]` and `zStd` to
  `[log(meanAndStdMin.std), log(meanAndStdMax.std)]` (note: clip bounds for
  `zStd` are **logs of the std bounds**, computed via
  `AgentParametersCannon.minZStd()/maxZStd()`).
* `agent.AgentParametersCannon` -- record `(meanAndStdInit, meanAndStdMin,
  meanAndStdMax, gradzMeanMax, gradzStdMax)`; `zInit()` converts
  `meanAndStdInit` to `(mean, log(std))` z-space.
* `envrionment.EnvironmentCannon` (sic -- Java package name is misspelled
  `envrionment`, confirmed a pre-existing typo, not a doc error) --
  `step(angle)`: ballistic range formula with a quadratic wind-resistance
  correction:
  `d = (1 - kp*v0^2) * v0^2 * sin(2*angle) / g`; `reward = -abs(d - D)`
  (negative absolute distance-to-target error). Returns
  `StepReturnCannon(reward, distance=d, angle)`.
* `envrionment.EnvironmentParametersCannon` -- record
  `(windResistanceCoefficient, speedInit, constantOfGravity,
  distanceTarget)` with accessor aliases `kp()/v0()/g()/D()`.
* `envrionment.StepReturnCannon` -- record `(reward, distance, angle)`.
* `trainer.EpisodeGeneratorCannon` -- same one-experience-per-episode shape
  as the bandit's generator.
* `trainer.ExperienceCannon` -- record `(action: double, stepReturn)`.
* `trainer.GradLogCalculatorContinuousAction` -- thin wrapper around
  `core.nextlevelrl.gradient.NormalDistributionGradientCalculator`,
  converting its `Pair<Double,Double>` result into a `GradientMeanAndLogStd`.
* `trainer.RecorderCannon` -- same shape as `RecorderBandit`, plus
  `addRecording(gMinusBase, base, experience, gradLog, meanAndStd)` which
  builds a `MeasuresCannon` and **prints it to stdout** (a Java debug
  `System.out.println` inside the recorder -- not worth preserving
  literally in Python, but note it exists).
* `trainer.TrainerCannon` -- the episode loop, **more involved than the
  bandit trainer**:
  ```
  base = 0
  for episode i in [0, nEpisodes):
      experience = generate one step
      returnAtT = experience.reward           # t==0 assertion, same as bandit
      lr = learningRateDecay.calcOut(i)        # decaying learning rate
      gradLog = gradLogCalculator.gradLog(action, meanAndStd)   # computed BEFORE update, using pre-update memory
      recorder.addRecording(returnAtT - base, base, experience, gradLog, meanAndStd)   # records (G - base), base, pre-update mean/std
      updateAgentMemory(lr, returnAtT - base, gradLog)          # baseline-subtracted return drives the update
      base = base + lr * (returnAtT - base)    # baseline itself updated by a moving-average-like rule, using the SAME lr as the policy update
  ```
  Note the **baseline update uses the same decayed learning rate as the
  policy update** and happens **after** the policy update, using the
  pre-update `returnAtT - base`.
* `trainer.TrainerDependenciesCannon` -- record bundling environment,
  agent, `TrainerParametersCannon`, a `LogarithmicDecay` (learning-rate
  schedule, built once from `learningRateStart/End/nEpisodes` in the
  factory `of(...)`), and `GradLogCalculatorContinuousAction`.
* `trainer.TrainerParametersCannon` -- record `(denomMinGradLog, nEpisodes,
  learningRateStart, learningRateEnd)`.

### CHAPTER -- factory (`chapters.ch10.factory`)

* `FactoryEnvironmentParametersBandit` -- `REWARD_COIN=1`,
  `HIGH_PROB=0.9`, `MODERATE_PROB=0.6`; `veryHighLeftProbability()` /
  `veryHighRightProbability()` / `highLeftProbability()` /
  `highRightProbability()`.
* `FactoryAgentParametersBandit` -- `highLeftProbability()` -> `z=[3,1]`,
  `equalProbability()` -> `z=[1,1]`, `highRightProbability()` -> `z=[1,3]`.
* `FactoryTrainerParameters` (bandit) -- `forTest()` (lr=0.1, 100 episodes),
  `highLearningRateFewEpis()` (lr=0.9, 100 episodes),
  `lowLearningRateManyEpis()` (lr=0.01, 10,000 episodes),
  `moderateLearningRateModerateEpis()` (lr=0.1, 500 episodes, unused by any
  runner but present).
* `FactoryEnvironmentParametersCannon` -- `createDefault()`:
  `windResistanceCoefficient=1e-5, speedInit=300.0,
  constantOfGravity=9.81, distanceTarget=800`.
* `FactoryAgentParametersCannon` -- `ANGLE_MAX_RAD = 45 deg in rad`,
  `INIT_ANGLE_MEAN = INIT_ANGLE_STD = pi/16` (~11 deg),
  `GRADZ_MEAN_MAX = GRADZ_STD_MAX = 1e-3`. `noClipping(mean,std)` (min/max
  set to `+/-Double.MAX_VALUE`, gradient clip effectively disabled),
  `clipIn0And45Degrees(mean,std)` (angle clipped to `[0, 45deg]`, std
  clipped to `[Double.MIN_VALUE, Double.MAX_VALUE]` -- i.e. std lower bound
  is Java's smallest positive double, not truly zero -- gradient still
  unclipped), `clipIn0And45DegreesAndGradient(mean,std)` (adds
  `gradzMeanMax/gradzStdMax = 1e-3`), `forRunning()` =
  `clipIn0And45DegreesAndGradient(INIT_ANGLE_MEAN, INIT_ANGLE_STD)`,
  `forRunningNoMeanClipping()` = `clipIn0And45Degrees(...)` (no gradient
  clip), `animation()` = same as `forRunning()` but with half the initial
  std.
* `FactoryTrainerParametersCannon` -- `forTest()` (denomMinGradLog=1e-5,
  1000 episodes, constant lr=0.01), `forRunning()` (denomMinGradLog=1e-3,
  10,000 episodes, lr decays 1e-3 -> 1e-4), `animation()` (denomMinGradLog=
  1e-3, 1000 episodes, constant lr=0.5).

### CHAPTER -- plotting (`chapters.ch10.plotting`)

* `MeasuresBandit` -- record `(sumRewards, probLeft, probRight,
  gradLogLeft, gradLogRight)`; `getMeasures(experiences, gradLog,
  probArray)` asserts exactly one experience.
* `MeasuresBanditEnum` -- `SUMREWARDS` ("Return"), `PROBLEFT`
  ("Probability left"), `PROBRIGHT` ("Probability right", **note:** maps
  `1 - probRight`, i.e. it re-derives prob-left from prob-right rather than
  reading `probLeft` directly -- same value either way but worth flagging
  as an odd indirection to preserve or simplify deliberately),
  `GRADLOGLEFT` ("Grad. log left"), `GRADLOGRIGHT` ("Grad. log right",
  **also** maps `1 - gradLogRight`, which is *not* a meaningful
  transformation of a gradient value the way it is for a probability --
  this looks like a copy-paste artifact from `PROBRIGHT`'s enum entry
  rather than intentional; flag as a Java oddity, do not silently
  replicate `1 - gradLogRight` as if it were meaningful).
* `MeasuresCannon` -- record `(returnMinusBase, base, angle, distance,
  gradLogZMean, gradLogZStd, mean, std)`.
* `MeasuresCannonEnum` -- `RETURN_MINUS_BASE`, `BASE` ("Base (m)"),
  `ANGLE` (converted to degrees), `DISTANCE` ("Distance (m)"),
  `GRADLOGZMEAN`, `GRADLOGZSTD`, `MEAN` ("Mean angle (Degrees)", converted),
  `STD` ("Std. angle (Degrees)", converted). Angle-valued measures are
  plotted in **degrees**, converted from the radians stored in the record.
* `ErrorBandPlotterBandit` / `ErrorBandPlotterCannon` -- structurally
  identical: `ofFiltering(recorder, path, addOn, nWindows)` (moving-average
  filtered band) vs. `ofNoFiltering(recorder, path, addOn)` (raw data,
  zero-width band, `nWindows=1` internally but unused since
  `isFiltering=false`). `plotAndSave(measures)` builds one chart per
  requested measure via `core.plotting_rl.progress_plotting.ErrorBandData`
  / `ErrorBandSaverAndPlotter` and `core.plotting_core.plotting_2d.ErrorBandCreator`,
  saving under `ConfigFactory.pathPicsConfig().ch10()`.

### CHAPTER -- animation (`chapters.ch10.animation`, not required per `CLAUDE.md`)

* `animation.bandit.AnimationBandit` (+ `BanditParams`, `SoundsBandit`,
  `coin.wav`) -- draws the bandit machine/arms/coin dispenser and a heat
  map of the two `z_array` memory parameters; plays a coin sound; has a
  no-op `empty()` used by `TrainerBandit.train()` when no live view is
  wanted.
* `animation.cannon.AnimationCannon` (+ `CannonParams`, `SoundsCannon`,
  three `.wav` files) -- draws the cannon firing, target, hit/miss dots,
  and a heat map of the learned mean/std angle; plays fire/hit/splat
  sounds; same `empty()` no-op pattern.
  Per `CLAUDE.md` ("Animations are not required"), these are **not**
  recommended for translation; the underlying trainers' `train()` (no
  animation) is the behavior that matters.

### RUNNER -- `src/run/java/ch10` (see section 3)

### TEST -- `src/test/java/chapters/ch10` (see section 7)

## 3. Runnable examples

* **`RunnerTrainerBandit`** -- `N_WINDOWS_FILTERING=10`, `IS_MANY_EPIS=false`.
  Builds `AgentBandit` from `equalProbability()` (`z=[1,1]`, i.e. starts at
  50/50), `EnvironmentBandit` from `veryHighLeftProbability()`
  (`probCoinLeftArm=0.9`, `rewardCoin=1`), trainer params from either
  `lowLearningRateManyEpis` or `highLearningRateFewEpis` depending on
  `IS_MANY_EPIS`. Trains, prints elapsed time and recorder size, then plots
  (a) `SUMREWARDS` with **filtering** (10 windows) to file
  `"banditReturn_manyEpis_" + IS_MANY_EPIS`, and (b) `PROBLEFT` +
  `GRADLOGLEFT` **without filtering** to file
  `"banditProbGradlog_manyEpis_" + IS_MANY_EPIS`. Output path:
  `ConfigFactory.pathPicsConfig().ch10()` (correct).

* **`RunnerTrainerBanditAnimation`** -- same setup as `RunnerTrainerBandit`
  but calls `trainer.train(animation)` with a live `AnimationBandit`. Not a
  recommended translation target (animation).

* **`RunnerTrainerCannon`** -- `N_WINDOWS_FILTERING=10`, `CLIP=true`.
  Builds `EnvironmentCannon` from `createDefault()`, `AgentCannon` from
  `forRunning()` (clipped) or `forRunningNoMeanClipping()` depending on
  `CLIP`, trainer params from `forRunning()` (10,000 episodes, lr decays
  1e-3 -> 1e-4). Trains, prints elapsed time, plots `RETURN_MINUS_BASE`,
  `BASE`, `ANGLE`, `DISTANCE`, `MEAN`, `STD` with **filtering** (10
  windows) to file `"cannon_clipped=" + CLIP`. Output path: `.ch10()`
  (correct).

* **`RunnerTrainerCannonAnimation`** -- trains with `AgentParametersCannon.animation()`
  / `TrainerParametersCannon.animation()` (1000 episodes, constant lr=0.5)
  and drives a live `AnimationCannon`. **Contains dead code**: imports
  several chapter-11 classes and a `plotting(...)` helper referencing
  chapter-11 types and `ConfigFactory.pathPicsConfig().ch11()`, but the
  call to `plotting(...)` in `main` is commented out -- confirmed
  leftover/copy-pasted code with no effect on runtime behavior (documented
  in `docs/chapter-10.md`, and independently visible in source: the
  `plotting(...)` call is commented out in `main`). Not a recommended
  translation target beyond noting the trainer still trains/animates
  correctly.

* **`RunnerCannonDistancePlotter`** -- not a training example. Sweeps
  firing angle from 0 to 90 degrees (`N_POINTS=100`, converted to radians)
  through `EnvironmentCannon.step(angle)` (using `createDefault()`
  parameters) and plots the resulting `distance` vs. `angle` (in degrees)
  curve via `core.plotting_rl.chart.ChartCreatorFactory.produceLine`.
  **Confirmed Java inconsistency** (matches `docs/chapter-10.md`): saves
  under `ConfigFactory.pathPicsConfig().ch11()` (chapter 11's picture
  folder) instead of `.ch10()`, even though it only uses chapter 10 code.
  A Python port should save to a chapter-10 output location, not literally
  reproduce the mix-up (flag the deviation in a comment, per `CLAUDE.md`).

## 4. Required core dependencies

### Already translated in `src/core/` -- reuse directly

* `src/core/gadget/math/mean_and_std.py` (`MeanAndStd`) -- **exact match**
  for `core.foundation.gadget.math.MeanAndStd` (`(mean, std)`,
  `of()` validates `std >= 0`). Used by `AgentCannon`/`MemoryCannon`/
  `AgentParametersCannon`/`GradLogCalculatorContinuousAction`/`MeasuresCannon`.
* `src/core/gadget/math/logarithmic_decay.py` (`LogarithmicDecay`) --
  **exact match** for `core.foundation.gadget.math.LogarithmicDecay`
  (same `C`/`gamma` derivation, same `calc_out(time)` bounds-checking).
  Used by `TrainerDependenciesCannon` for the decaying learning rate.
* `src/core/util/math_util.py` (`clip`) -- matches `MathUtil.clip`, needed
  by `MemoryCannon.clip()` and `GradientMeanAndLogStd.clip(...)`.
* `src/core/gadget/normal_distribution/normal_sampler.py`
  (`NormalSampler`) -- present, but **not the class chapter 10 actually
  uses**. `AgentCannon` uses `core.foundation.gadget.normal_distribution.NormDistributionSampler`
  (a *different*, unseeded-`Random`-per-instance Java class whose method
  is `sampleFromNormDistribution(mean, std)`, no `Pair` overload needed
  here), not `NormalSampler` (which the Python port already mirrors via
  `generate_sample()`, no `mean/std` args at call time). The two Java
  classes are near-duplicates of each other (see section 10) -- the
  already-translated `NormalSampler.of(mean, std).generate_sample()` is
  behaviorally equivalent to what `NormDistributionSampler.sampleFromNormDistribution(mean, std)`
  needs (`random.gauss(mean, std)` either way), so this is a **naming/call-shape
  gap, not a missing algorithm**: chapter 10 code should either reuse
  `NormalSampler` directly (constructing/replacing it each call, or adding
  a stateless `sample(mean, std)` free function) or a thin adapter -- a
  judgment call for the converter, not a new class needed from scratch.

### Missing -- must be added to `src/core/`

* **`core.foundation.gadget.math.SoftMax`** -- no Python equivalent exists
  (confirmed: no `softmax.py`/softmax function anywhere under `src/core/`).
  Needed by `AgentBandit.actionProbabilities()`. Small, numerically-stable
  (max-subtraction) softmax over a `list[float]`/`np.ndarray` -- a few
  lines, `core.foundation.gadget.math.SoftMax.softmax(double[])`'s exact
  algorithm (subtract max before exponentiating, normalize by sum) should
  be preserved for numerical stability, not simplified to a naive
  `exp(x)/sum(exp(x))`.
* **`core.foundation.gadget.math.MeanAndStdMemoryParameters`** -- no Python
  equivalent. A `(zMean, zStd)` pair distinct from `MeanAndStd` (this one
  holds *log-std z-space* values, not `(mean, std)` directly) -- needed by
  `MemoryCannon`. Small dataclass, same shape as the already-translated
  `MeanAndStd` but without the `std >= 0` validation (since `zStd` is a log
  and can be negative).
* **`core.foundation.gadget.math.MeanAndLogStd`** -- no Python equivalent.
  Used only as the internal payload of `GradientMeanAndLogStd` (below); a
  Python port could fold this directly into `GradientMeanAndLogStd` rather
  than porting it as a separate wrapper class (judgment call, flag if
  collapsed).
* **`core.foundation.gadget.normal_distribution.NormDistributionSampler`**
  -- see note above; either port literally (`sampleFromNormDistribution(mean,std)`
  method on an unseeded sampler class) or fold into/reuse `NormalSampler`.
  Flag whichever choice is made.
* **`core.nextlevelrl.gradient`** package (entire package -- confirmed
  empty of Python equivalents; only `radial_basis` exists under
  `src/core/nextlevelrl/` today):
  * `GradientMeanAndLogStd` -- `(mean, std)` gradient pair with a
    `clip(meanMax, logStdMax)` method (clips `mean` to `[-meanMax,meanMax]`,
    `std`/logStd-gradient to `[-logStdMax,logStdMax]`, via `MathUtil.clip`
    -- already-translated `clip` reused here). Needed by `AgentCannon`,
    `MemoryCannon`, `GradLogCalculatorContinuousAction`, `MeasuresCannon`.
  * `NormalDistributionGradientCalculator` -- the actual continuous-action
    policy-gradient math (formulas in section 6). Needed by
    `GradLogCalculatorContinuousAction`.
  * `SafeGradientClipper` -- **confirmed not referenced anywhere in
    chapter 10** (grep returned no matches under
    `chapters/ch10`). It exists in the same Java package as
    `GradientMeanAndLogStd`/`NormalDistributionGradientCalculator` and is
    reused by other chapters per `docs/chapter-10.md`'s note that
    `core.nextlevelrl.gradient` is "also used by chapter 11's
    AgentLunar" -- **not needed for a chapter-10-only translation**;
    defer to whichever chapter actually calls it (do not port
    speculatively for chapter 10).
  * `FiniteDiffGradientCalculator` -- also not referenced by chapter 10
    (not imported by any ch10 file); skip for this chapter.

### Not needed (Java-only, no Python equivalent required)

* `core.foundation.config.ConfigFactory`/`PathAndFile`/`PlotConfig`/
  `PathPicsConfig` -- per ch2-ch9 precedent, Python plotting functions
  return `Axes`/`Figure`; the runner optionally calls
  `plt.savefig(...)`/`plt.show()`.
* `core.plotting_core.plotting_2d.ErrorBandCreator`,
  `core.plotting_rl.progress_plotting.ErrorBandData` /
  `ErrorBandSaverAndPlotter` -- **this is the exact moving-average
  error-band algorithm already promoted to**
  `src/core/plotting_rl/error_band_moving_average.py`
  (`plot_error_band_moving_average`) during chapter 9's translation (see
  that file's docstring, which explicitly distinguishes it from the
  mean+/-std-over-a-swept-x-axis `error_band_plotter.py`). **Reuse it
  directly** -- confirmed the algorithm matches
  (`length_window = max(1, len(y)//n_windows)`, filtered line + smoothed
  abs-residual band). One gap: the existing Python helper only implements
  the **filtered** variant; chapter 10's `ErrorBandPlotterBandit`/`Cannon`
  also need an **unfiltered** variant (`ofNoFiltering`: raw `y_data` plotted
  directly with a zero-width band) for `RunnerTrainerBandit`'s PROBLEFT/
  GRADLOGLEFT plot -- either add a `filter: bool = True` parameter to the
  existing function or a small sibling function; this is a natural,
  additive extension of an already-shared core file, not new machinery.
* `core.plotting_rl.chart.ChartCreatorFactory` (used by
  `RunnerCannonDistancePlotter`) -- translate as a plain matplotlib line
  plot (`ax.plot(angles_deg, distances)`); no chapter-10-specific
  reusable abstraction needed for a single sweep-and-plot runner.
* `core.foundation.gadget.timer.CpuTimer` -- diagnostic logging only; use
  `time.perf_counter()` inline if wanted, per ch8/ch9 precedent.
* `core.foundation.util.collections.*` (`ArrayUtil`,
  `List2ArrayConverterUtil`, `ListCreatorUtil.createListWithOneHot`, etc.)
  and `core.foundation.util.unit_converter.UnitConverterUtil` -- replace
  with plain Python/NumPy (`np.array` arithmetic for `ArrayUtil.add`/
  `multiplyWithValue`/`negate`; a one-hot vector via `np.eye(n)[i]` or a
  list comprehension; `math.radians`/`math.degrees` for the angle
  conversions used throughout `MeasuresCannonEnum` and
  `RunnerCannonDistancePlotter`).
* `com.google.common.base.Preconditions`, Lombok annotations -- replaced
  by plain `if`/`raise ValueError(...)` and idiomatic dataclasses, as
  elsewhere.
* `core.animation` (entire package) and chapter 10's own `animation`
  subpackage -- per `CLAUDE.md`, animations are not required; skip unless
  explicitly requested later.
* `org.apache.commons.math3.util.Pair` -- Java-only glue for
  `NormalDistributionGradientCalculator`'s return type; a Python port
  should just return a `(grad_mean, grad_log_std)` tuple or construct
  `GradientMeanAndLogStd` directly, no `Pair`-equivalent needed.

## 5. Architecture / dependency flow

Two independent flows, mirroring the bandit/cannon package split with no
shared chapter-10-local domain code between them:

```
run (RunnerTrainerBandit)
  -> factory (FactoryAgentParametersBandit, FactoryEnvironmentParametersBandit, FactoryTrainerParameters)
    -> bandit.domain.agent (AgentBandit -> MemoryBandit)
      -> core.gadget.math (SoftMax [MISSING])
    -> bandit.domain.environment (EnvironmentBandit)
    -> bandit.domain.trainer (TrainerDependenciesBandit -> EpisodeGeneratorBandit, GradLogCalculatorDiscreteActions -> TrainerBandit -> RecorderBandit)
  -> plotting (MeasuresBandit/Enum, ErrorBandPlotterBandit)
    -> core.plotting_rl.error_band_moving_average [ALREADY TRANSLATED, needs unfiltered variant]
```

```
run (RunnerTrainerCannon)
  -> factory (FactoryAgentParametersCannon, FactoryEnvironmentParametersCannon, FactoryTrainerParametersCannon)
    -> cannon.domain.agent (AgentCannon -> MemoryCannon)
      -> core.gadget.normal_distribution (NormDistributionSampler [GAP -- reuse/adapt NormalSampler])
      -> core.nextlevelrl.gradient (GradientMeanAndLogStd [MISSING])
    -> cannon.domain.envrionment (EnvironmentCannon)  # note misspelled package
    -> cannon.domain.trainer (TrainerDependenciesCannon -> EpisodeGeneratorCannon, GradLogCalculatorContinuousAction -> TrainerCannon -> RecorderCannon)
      -> core.gadget.math.logarithmic_decay [ALREADY TRANSLATED]
      -> core.nextlevelrl.gradient.NormalDistributionGradientCalculator [MISSING]
  -> plotting (MeasuresCannon/Enum, ErrorBandPlotterCannon)
    -> core.plotting_rl.error_band_moving_average [ALREADY TRANSLATED, needs unfiltered variant]
```

```
run (RunnerCannonDistancePlotter)  -- standalone, no trainer/agent involved
  -> factory (FactoryEnvironmentParametersCannon)
    -> cannon.domain.envrionment (EnvironmentCannon)
  -> plain matplotlib line plot (angle in degrees vs. distance)
```

Both trainers share the identical single-step episode shape (`EpisodeGeneratorX.generate()`
always returns a length-1 list, `t==0`-asserted return calculation) -- this
is a strong candidate for a shared "one-step trainer" pattern if a
chapter-converter wants to reduce duplication, but the Java code keeps
them fully separate (no shared trainer base class), so preserving that
separation (or deliberately unifying it) is a decision for the
chapter-converter step, not settled here.

## 6. Behavior that must be preserved

**Discrete-action policy gradient (bandit)**:
```
probs   = softmax(z_array)              # [p_left, p_right]
action  = LEFT if U(0,1) < probs[0] else RIGHT
G(t)    = reward                        # single-step episode, no discounting
grad_log[i] = onehot(action_index)[i] - probs[i]
z_array += learning_rate * G(t) * grad_log
```
Order in `TrainerBandit.train`: probabilities and grad-log are computed
from the **pre-update** memory in the same iteration that then updates
that memory -- verify a Python port queries `actionProbabilities()`/
computes `gradLog` *before* calling `updateMemory`, not after.

**Continuous-action policy gradient with baseline (cannon)**:
```
mean, std = zMean, exp(zStd)                      # log-std parameterization
action    = Normal(mean, std).sample()
d         = (1 - kp*v0^2) * v0^2 * sin(2*action) / g
reward    = -abs(d - target_distance)
G(t)      = reward
lr        = learning_rate_decay.calc_out(episode)  # decays learningRateStart -> learningRateEnd over nEpisodes
denom     = max(std^2, denomMinGradLog)             # gradient-calculator's smallest-denominator floor
grad_mean   = (action - mean) / denom
grad_logstd = (action - mean)^2 / denom - 1
grad_clipped = clip(grad_mean, +/-gradzMeanMax), clip(grad_logstd, +/-gradzStdMax)
zMean += grad_clipped.mean * lr * (G(t) - base)
zStd  += grad_clipped.std  * lr * (G(t) - base)
zMean  = clip(zMean, meanAndStdMin.mean, meanAndStdMax.mean)
zStd   = clip(zStd,  log(meanAndStdMin.std), log(meanAndStdMax.std))
base   = base + lr * (G(t) - base)                  # baseline update AFTER the memory update, same lr
```
Critical ordering/behavior to preserve exactly (section 2/3 detail):
1. `gradLog` and `meanAndStd` recorded/used are the **pre-update** values
   for that episode.
2. The **baseline is subtracted from the return** both for the recorded
   measure (`G - base`) and for the actual memory update (`learningRate *
   (G - base)`, not `learningRate * G`).
3. Gradient clipping happens **before** adding to memory; value clipping
   (`MemoryCannon.clip()`) happens **after** adding to memory, every step,
   unconditionally (even when the clip factory uses `+/-Double.MAX_VALUE`
   bounds, i.e. is a practical no-op for `noClipping`/`forRunningNoMeanClipping`
   agent params but the *code path* still executes).
4. `base` is updated **after** the policy-memory update, using the same
   `lr` value computed for that episode (not a separately-scheduled
   baseline learning rate).
5. Learning rate is **per-episode-decayed** for cannon
   (`LogarithmicDecay.calc_out(episode_index)`) but **constant** for bandit
   (`TrainerParametersBandit.learningRate` is a fixed value, no decay
   anywhere in the bandit trainer).

**Single-step-episode assumption is load-bearing**: both
`TrainerBandit`/`TrainerCannon` call a `getReturnAtTime` helper that
**asserts `t == 0`** (`Preconditions.checkArgument(t == 0, ...)`) -- these
trainers are not generalized multi-step trainers narrowed to one step by
convention; they are hard-coded to reject anything but a single-experience
episode. A Python port should preserve this as an explicit assertion/guard
if the same `getReturnAtTime`-style helper is kept, not silently drop it
as dead code.

**Softmax numerical stability**: `SoftMax.softmax` subtracts the max input
value before exponentiating (`exp(x_i - max)`) -- preserve this for
numerical stability with the same result as a naive softmax, not a
simplification.

**Log-std parameterization for the cannon agent's std**: memory stores
`zStd = log(std)`, not `std` directly; `mean()/std()` accessors exponentiate.
This is why `MemoryCannon.clip()`'s std bounds are `log(meanAndStdMin.std)`/
`log(meanAndStdMax.std)` rather than the raw std bounds -- a Python port
must clip in z-space (log-std), not clip the exponentiated std and
re-log it (subtly different due to clip-then-transform vs.
transform-then-clip ordering, though for monotonic `exp`/`log` these
happen to commute here -- still, match the Java's exact operation order:
clip `zStd` directly against pre-computed log bounds).

**`GradLogCalculatorDiscreteActions` worked-example values** (from
`TestGradLogCalculator`, useful regression fixtures): `probArray=[0.5,0.5]`,
action 0 -> `[0.5,-0.5]`; action 1 -> `[-0.5,0.5]`;
`probArray=[0.7311,0.2689]`, action 0 -> `[0.2689,-0.2689]`.

**`NormalDistributionGradientCalculator` worked-example values** (from
`TestGradLogCalculatorContinuousAction`, `denomMinGradLog` from
`FactoryTrainerParametersCannon.forTest()=1e-5`): `(a=4,m=2,s=2.72)` ->
`(gradzm=0.27, gradzs=-0.46)` (book's worked example 10.9);
`(a=0,m=0,s=1)` -> `(0,-1)`; `(a=1,m=0,s=1)` -> `(1,0)`;
`(a=2,m=2,s=2.72)` -> `(0,-1.0)`; `(a=0,m=2,s=2.72)` -> `(-0.27,-0.46)`.
Worth porting these exact cases as regression tests.

**Stochastic behavior / random-number handling**: bandit action choice
(`U(0,1)` vs. cumulative prob threshold) and coin-toss reward
(`U(0,1)` vs. per-arm probability) both use unseeded uniform randomness;
cannon action choice uses an unseeded Gaussian sample. No seeding is done
anywhere in the Java chapter-10 code (confirmed: `NormDistributionSampler`
constructs `new Random()` with no seed, `RandUtil.randomNumberBetweenZeroAndOne()`
likewise). Tests that depend on stochastic outcomes (e.g.
`TestAgentBandit.givenLeft_thenMostlyLeftAction`) use large sample counts
(`N_ITER=100`) and loose thresholds (`>80`/`<20`) rather than seeding --
preserve this style (statistical assertions over many draws) rather than
introducing a fixed seed that Java doesn't have, unless a Python-side test
strategy explicitly wants determinism (a reasonable, flaggable deviation
if adopted, per `CLAUDE.md`'s testing guidance not to weaken assertions).

## 7. Existing Java tests

* `TestAgentBandit` -- action-probability sign checks for
  high-left/equal/high-right initial `z`; statistical action-count checks
  over 100 draws (`>80`/`<20` thresholds); `updateMemory` moves action
  distribution as expected (large negative-then-positive gradient push).
* `TestAgentCannon` -- initial `meanAndStd()` matches `AgentParametersCannon`
  exactly (no clipping variant); 10 sampled actions all within `+/-3*std`
  (sigma-rule sanity check, not a tight bound); `updateMemory` exact
  arithmetic check: `mean_new == mean + lr*gradLog.mean()`,
  `log(std_new) == log(std_old) + lr*gradLog.std()` (tolerance `1e-5`),
  and `std_new > std_old` for the specific test's positive gradient.
* `TestEnvironmentBandit` -- 100-draw statistical reward-sum checks (`>80`/
  `<=80` thresholds) for left-better/right-better environments crossed with
  LEFT/RIGHT actions -- confirms the environment's probability wiring, not
  exact values.
* `TestEnvironmentCannon` -- for two different angles, reward is negative
  (target not exactly hit) and distance is roughly `1000 +/- 500` (loose
  sanity bound, `createDefault()` params, `distanceTarget=800`); returned
  `angle` exactly echoes the input action.
* `TestGradLogCalculator` -- exact worked-example values for the discrete
  grad-log formula (section 6) -- **the chapter's clearest, most portable
  regression fixture**.
* `TestGradLogCalculatorContinuousAction` -- parameterized (`@CsvSource`)
  exact worked-example values for the continuous grad-log formula (section
  6), including the book's own worked example 10.9 -- equally strong
  regression fixture, tolerance `1e-3`.
* `TestMemoryBandit` -- constructor/`add`/length-mismatch-throws/getter
  round-trip on a plain `[1.0, 2.0]` `z_array`.
* `TestMemoryCannon` -- init mean/std exact match; `add(gradLog, alphaG)`
  exact arithmetic (`mean += alphaG*gradLog.mean()`,
  `std == exp(zStd + alphaG*gradLog.std())`); `clip()` clamps out-of-range
  `(mean=2,std=3)` down to `(mean=1,std=2)` given `min=(-1,0)`,
  `max=(1,2)`; `clip()` is a no-op when already in-range (using
  `FactoryAgentParametersCannon.noClipping`).
* `TestRecorderBandit` -- empty-recorder check; add/size/trajectory
  round-trip using `.withSumRewards(...)` to build a second measure from
  the first (the `@With`-generated wither -- a Python port should support
  an equivalent "copy with one field changed" pattern, e.g.
  `dataclasses.replace`).
* `TestTrainerBandit` -- end-to-end: 100 episodes, `equalProbability` agent
  vs. `veryHighLeftProbability` (`0.9`) environment, `forTest()` params
  (lr=0.1) -- after training, `probs[0] > 0.7` and `probs[1] < 0.3`, and
  the average recorded reward across all episodes `> 0.5`. **The chapter's
  only end-to-end bandit regression test** -- worth porting with the same
  tolerances/episode count since it is the closest thing to proof the
  discrete policy-gradient update actually learns.
* `TestTrainerCannon` -- end-to-end: `forRunning()` params (10,000
  episodes, lr 1e-3 -> 1e-4), `forRunning()` agent params (clipped to
  0-45deg). After training, recorder size equals `nEpisodes`, and the
  learned mean angle is within `0.1 rad` (~5.7deg) of `32deg` (a value the
  test hard-codes as the expected optimum for `createDefault()`'s
  800m-target/300m/s/1e-5-wind-coefficient ballistic setup -- **the
  chapter's only end-to-end cannon regression test**, and the most
  expensive one to run (10,000 episodes) -- worth porting with the same
  tolerance, but consider whether a smaller `nEpisodes` smoke variant is
  also warranted per `CLAUDE.md`'s "small workloads where practical"
  guidance for runner smoke tests specifically (this is a domain-level
  correctness test, not a runner smoke test, so the full 10,000-episode
  version should still exist somewhere).

No Java test exists for `EpisodeGeneratorBandit`/`EpisodeGeneratorCannon`,
`TrainerDependenciesBandit`/`Cannon`, `RecorderCannon`, any factory class,
or any plotting class (`MeasuresBandit`/`Cannon`, the `*Enum`s,
`ErrorBandPlotterBandit`/`Cannon`) -- these are exercised only indirectly
through the trainer/runner tests above.

## 8. Plotting behavior

All chapter-10 plots are **error-band charts over episode index** (x-axis
label "Episode" throughout, via `ErrorBandPlotterBandit`/`Cannon`), using
the moving-average filtering algorithm already ported to
`src/core/plotting_rl/error_band_moving_average.py` (section 4) -- either
filtered (smoothed line + volatility band) or unfiltered (raw line, zero
band), one point per episode.

**Bandit -- `RunnerTrainerBandit`**:
* Chart 1 (filtered, 10 windows): **SUMREWARDS** ("Return") -- the
  per-episode reward (0 or `rewardCoin=1`); should trend upward and
  smooth out as the agent learns to favor the higher-payout arm.
* Chart 2 (unfiltered, raw): **PROBLEFT** ("Probability left") and
  **GRADLOGLEFT** ("Grad. log left") on separate charts -- probability
  should trend toward 1.0 (favoring LEFT, since the environment pays out
  more on LEFT) and grad-log-left should trend toward 0 as the policy
  converges (gradient shrinks near the optimum).

**Cannon -- `RunnerTrainerCannon`** (all filtered, 10 windows), each its
own chart:
* **RETURN_MINUS_BASE** -- `G(t) - base`, the baseline-subtracted reward
  actually driving the update; should hover near/trend toward 0 as the
  baseline tracks the mean return.
* **BASE** ("Base (m)") -- the running baseline value; should converge
  toward the (negative-of-distance-error) mean return.
* **ANGLE** (degrees) -- the sampled firing angle per episode; should
  narrow around the optimal angle as std shrinks... but note std has no
  enforced downward pressure in the gradient math itself (this is what
  the mean/std charts below show).
* **DISTANCE** ("Distance (m)") -- resulting projectile distance per
  episode; should converge toward `distanceTarget=800`.
* **MEAN** ("Mean angle (Degrees)") -- the learned policy mean, converted
  from radians; should converge toward the optimal firing angle (~32deg
  per `TestTrainerCannon`'s fixture, for the default environment
  parameters).
* **STD** ("Std. angle (Degrees)") -- the learned policy std, converted
  from radians; expected to shrink over training as the policy becomes
  more confident (exploration-to-exploitation narrowing), though this is
  an emergent property of the gradient dynamics, not a scheduled decay
  (unlike the learning rate, which *is* explicitly scheduled).

**`RunnerCannonDistancePlotter`** -- not an error-band chart: a single
line, x-axis = firing angle in degrees (0-90, 100 points), y-axis =
resulting distance in meters, using `EnvironmentCannon.step` directly with
no agent/training involved. Purely illustrates the environment's
distance-vs-angle response curve (expected to look roughly like a scaled
`sin(2*angle)` shape per the ballistic formula, peaking near 45deg absent
the small wind-resistance correction) -- useful context for why ~32deg
(not 45deg) is the optimal angle in `TestTrainerCannon`'s fixture, since
the wind-resistance term `(1 - kp*v0^2)` and the fixed target distance
combine to shift the reward-maximizing angle away from the no-wind
ballistic optimum.

## 9. Suggested Python files

New core files (shared, since `core.nextlevelrl.gradient` is documented as
reused by chapter 11's `AgentLunar`, and `SoftMax`/log-std memory types are
generic building blocks, not bandit/cannon-specific):

```
src/core/gadget/math/softmax.py                    # SoftMax.softmax (numerically stable)
src/core/gadget/math/mean_and_std_memory_parameters.py   # MeanAndStdMemoryParameters (zMean, zStd)
src/core/nextlevelrl/gradient/
  gradient_mean_and_log_std.py    # GradientMeanAndLogStd (+ .clip(), folding in MeanAndLogStd or not -- judgment call)
  normal_distribution_gradient_calculator.py   # NormalDistributionGradientCalculator (gradient math, section 6)
  # SafeGradientClipper / FiniteDiffGradientCalculator NOT needed for ch10 (section 4) -- defer to whichever chapter uses them
src/core/plotting_rl/error_band_moving_average.py   # EXTEND existing file with an unfiltered variant (section 4)
```

Decide and note explicitly (section 10): whether to literally port
`NormDistributionSampler` as a distinct class, or reuse/adapt the
already-translated `NormalSampler` for `AgentCannon.choose_action()`.

New chapter-10 files (mirroring the Java package split):

```
src/chapters/ch10/
  bandit/domain/
    agent/agent_bandit.py           # AgentBandit
    agent/memory_bandit.py          # MemoryBandit
    agent/agent_parameters_bandit.py  # AgentParametersBandit
    environment/action_bandit.py      # ActionBandit (enum)
    environment/environment_bandit.py # EnvironmentBandit
    environment/environment_parameters_bandit.py  # EnvironmentParametersBandit
    environment/step_return_bandit.py # StepReturnBandit
    trainer/episode_generator_bandit.py       # EpisodeGeneratorBandit
    trainer/experience_bandit.py              # ExperienceBandit
    trainer/grad_log_calculator_discrete_actions.py  # GradLogCalculatorDiscreteActions
    trainer/recorder_bandit.py                # RecorderBandit
    trainer/trainer_bandit.py                 # TrainerBandit
    trainer/trainer_dependencies_bandit.py    # TrainerDependenciesBandit
    trainer/trainer_parameters_bandit.py      # TrainerParametersBandit
  cannon/domain/
    agent/agent_cannon.py            # AgentCannon
    agent/memory_cannon.py           # MemoryCannon
    agent/agent_parameters_cannon.py # AgentParametersCannon
    environment/environment_cannon.py            # EnvironmentCannon (spell correctly in Python, unlike Java's "envrionment" typo)
    environment/environment_parameters_cannon.py # EnvironmentParametersCannon
    environment/step_return_cannon.py            # StepReturnCannon
    trainer/episode_generator_cannon.py          # EpisodeGeneratorCannon
    trainer/experience_cannon.py                 # ExperienceCannon
    trainer/grad_log_calculator_continuous_action.py  # GradLogCalculatorContinuousAction
    trainer/recorder_cannon.py                   # RecorderCannon
    trainer/trainer_cannon.py                    # TrainerCannon
    trainer/trainer_dependencies_cannon.py       # TrainerDependenciesCannon
    trainer/trainer_parameters_cannon.py         # TrainerParametersCannon
  factory/
    factory_environment_parameters_bandit.py
    factory_agent_parameters_bandit.py
    factory_trainer_parameters_bandit.py         # (FactoryTrainerParameters -- rename for clarity, both scenarios have a "FactoryTrainerParameters*")
    factory_environment_parameters_cannon.py
    factory_agent_parameters_cannon.py
    factory_trainer_parameters_cannon.py
  plotting/
    measures_bandit.py         # + MeasuresBanditEnum
    measures_cannon.py         # + MeasuresCannonEnum
    error_band_plotter_bandit.py   # thin wrapper over the (extended) shared moving-average band helper
    error_band_plotter_cannon.py   # same

run/ch10/
  runner_trainer_bandit.py
  runner_trainer_cannon.py
  runner_cannon_distance_plotter.py   # save to a ch10 output location, NOT literally reproducing the ch11() bug

tests/chapters/ch10/
  test_agent_bandit.py
  test_agent_cannon.py
  test_environment_bandit.py
  test_environment_cannon.py
  test_grad_log_calculator_discrete_actions.py     # port exact worked-example values
  test_grad_log_calculator_continuous_action.py    # port exact worked-example values incl. book ex. 10.9
  test_memory_bandit.py
  test_memory_cannon.py
  test_recorder_bandit.py
  test_trainer_bandit.py     # end-to-end, same tolerances as Java
  test_trainer_cannon.py     # end-to-end, same tolerances as Java (consider a smaller-nEpisodes smoke variant too)

tests/core/
  test_softmax.py
  test_gradient_mean_and_log_std.py
  test_normal_distribution_gradient_calculator.py
```

## 10. Risks and ambiguities

* **Two near-duplicate Java Gaussian-sampler classes**
  (`core.foundation.gadget.normal_distribution.NormDistributionSampler`,
  used by chapter 10's `AgentCannon`, vs. the already-translated
  `NormalSampler`, used elsewhere) -- differ only in call shape
  (`sampleFromNormDistribution(mean,std)` per call vs. `mean/std` fixed at
  construction, `generate_sample()` per call) but are behaviorally
  identical (`mean + std * gauss()`). A Python port unifying them (e.g.
  adding a stateless `sample(mean, std)` helper next to `NormalSampler`,
  or just calling `random.gauss(mean, std)` directly in `AgentCannon`) is
  a reasonable simplification but should be **flagged as a deliberate
  deviation**, not silently done, per the same reasoning `ch9-analysis.md`
  applied to the two near-duplicate `Weights` classes.
* **`MeasuresBanditEnum.GRADLOGRIGHT` maps `1 - gradLogRight`** (section
  2) -- this is very likely a copy-paste artifact from the adjacent
  `PROBRIGHT` entry (`1 - probRight` correctly re-derives prob-left as
  `pi(LEFT) = 1 - pi(RIGHT)`, a meaningful transform for probabilities
  summing to 1; `1 - gradLogRight` has no such interpretation for a
  gradient, which is not probability-like and does not sum to 1 with its
  counterpart). Flag this as a suspected Java bug/inconsistency for the
  translation step rather than silently replicating a likely-unintended
  formula; but since `java-analyzer` does not modify or fix Java (or
  decide Python behavior), this should be called out explicitly wherever
  the chapter-converter builds the Python `MeasuresBanditEnum` equivalent,
  with a decision made and documented (preserve literally for
  parity-with-Java-output, or fix and note the deviation) rather than left
  ambiguous.
* **`RunnerCannonDistancePlotter`'s `ch11()` output-path bug** (section 3,
  matches `docs/chapter-10.md`'s own note) -- confirmed in source. Python
  runner should save to a chapter-10 location; note the Java bug in a
  comment rather than reproducing it.
* **`RunnerTrainerCannonAnimation`'s dead chapter-11 imports/`plotting()`
  method** (section 3, matches `docs/chapter-10.md`) -- confirmed
  commented-out in source; not relevant to a non-animated Python
  translation at all (skip cleanly, nothing to preserve).
* **Log-std clip-bound derivation order** (section 6, point on
  `MemoryCannon.clip()`) -- `zStd`'s clip bounds are pre-computed as
  `log(meanAndStdMin.std)`/`log(meanAndStdMax.std)` in
  `AgentParametersCannon.minZStd()/maxZStd()`, not derived inline in
  `MemoryCannon.clip()`. A Python port should preserve this precomputation
  (or verify strict equivalence if inlined), especially since
  `noClipping()`'s `meanAndStdMin.std = Double.MIN_VALUE` (Java's smallest
  positive double, ~4.9e-324) makes `log(Double.MIN_VALUE)` an extreme but
  finite negative number -- confirm the Python equivalent (`sys.float_info.min`
  or similar) doesn't produce `-inf` or a domain error if this exact
  boundary value is carried over literally, or choose a more idiomatic
  Python sentinel (e.g. a very large negative number, or just `-math.inf`
  for the log-space bound directly) and flag the choice.
* **Baseline update timing** (section 6, `TrainerCannon.train`) -- `base`
  is updated *after* the memory update, using the pre-update `returnAtT -
  base` and the same episode's decayed `lr`. This is easy to get subtly
  wrong (e.g. updating `base` before the memory update, or using a
  post-update return) without changing any single-episode test's outcome
  but changing the entire training trajectory's convergence dynamics --
  verify against `TrainerCannon.java` lines 51-52 exactly when porting.
* **No Java test exists for the full `RunnerTrainerBandit`/`RunnerTrainerCannon`
  runners themselves** (only their underlying trainers, via
  `TestTrainerBandit`/`TestTrainerCannon`) -- a Python-only runner smoke
  test (small `nEpisodes`, per `CLAUDE.md`'s guidance) is a reasonable
  *addition*, not a literal translation of anything in Java, consistent
  with ch4/ch7/ch8/ch9 precedent noted in earlier chapter analyses.
* **`RecorderCannon.addRecording`'s `System.out.println`** (section 2) --
  a Java debug print with no return value or test dependency; safe to
  drop entirely in the Python port (or replace with a `logging.debug`
  call at most) rather than preserved as meaningful behavior.
