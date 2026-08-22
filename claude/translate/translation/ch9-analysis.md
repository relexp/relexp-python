# Chapter 9 Analysis (Java -> Python)

Analysis only. No Python or Java files were created or modified.

## 1. Chapter purpose

Chapter 9 is not an agent/environment/trainer chapter like 2-8; it is a
**function-approximation toolbox** chapter. It demonstrates three
increasingly complex ways to fit a function from data using gradient
descent, laying groundwork that later chapters (11's Lunar Lander RBF
memory, 12's inverted-pendulum neural agent, 14's Pong RBF long-term
memory) build on:

1. **Hand-rolled linear regression via batch gradient descent**
   (`gradient_descent` package: `LinearFitter`, `PhiExtractor`,
   `WeightUpdaterLinear`, `OutPutCalculator`) -- a linear model
   `y = w . phi(x)` fit by averaging per-sample gradients over a
   configurable batch size, sampled without replacement each epoch.
2. **Radial-basis-function (RBF) networks** (`core.nextlevelrl.radial_basis`,
   used directly -- chapter 9 has no RBF-specific domain code of its own)
   -- Gaussian kernels with normalized activations, fit the same
   gradient-descent way but per-kernel weight instead of per-feature.
   Exercised in 1D (single-kernel activation-vs-sigma plot, 6-kernel
   mini-batch line fit) and 2D (400-kernel grid fit to a sinusoidal
   surface, heat-map comparison).
3. **A small Deeplearning4j neural network** (one dense ReLU layer, one
   linear output layer, Adam optimizer, MSE loss) fit to `y = x`, used to
   demonstrate both successful training and a **deliberate failure mode**
   (negative-constant weight initialization kills ReLU gradients).

RL concepts demonstrated: none of chapter 9 is reinforcement learning in
the agent/environment sense -- there is no state, action, reward, policy,
or episode anywhere in this chapter. It is the supervised-learning
machinery (gradient descent, RBF function approximation, a neural net)
that chapters 11/12/14 later plug into an RL loop as a *value/memory*
approximator. Stochastic behavior is limited to `TrainData.createBatch`'s
without-replacement mini-batch sampling; there is no exploration, no
random-number-driven environment transition, and no episode/terminal
concept at all.

`docs/chapter-09.md` is accurate and consistent with the source for
everything checked below. It explicitly calls out one Java inconsistency
itself (see section 10): `RunnerLinearFitter` saves its charts under
`ConfigFactory.pathPicsConfig().ch11()` instead of `.ch9()` -- confirmed
directly in the source (`RunnerLinearFitter.java` lines 58/61). No other
documentation/source disagreement was found.

## 2. Relevant Java files

### CHAPTER -- gradient_descent (in place of `domain`)

* `LinearFitter` (`gradient_descent/LinearFitter.java`) -- orchestrates
  fitting: holds `TrainData`, a `WeightUpdaterLinear`, the `Weights`
  being learned, an `OutPutCalculator`, and a `CpuTimer`.
  `fit(nEpochs, batchSize)` runs `nEpochs` calls to
  `updater.updateWeights(data.createBatch(batchSize), weights)`.
  `fitAndReturnErrorPerEpoch(nEpochs, batchSize)` is the same loop but
  additionally records the **mean absolute error over the full data set**
  (not just the current batch) *before* each epoch's update, giving one
  error value per epoch, `nEpochs` long (the first entry is the error of
  the still-all-zero initial weights). `calcOutputs`/`calcOut` evaluate
  the fitted model via `OutPutCalculator`.
* `PhiExtractor` (`gradient_descent/PhiExtractor.java`) -- holds a list of
  `ToDoubleFunction<List<Double>>` feature functions applied to an input
  vector to build `phi`. `RunnerLinearFitter` configures it with a bias
  term (`x -> 1`) and the identity feature (`x -> x.get(0)`) -- i.e. a
  1D-input, 2-weight linear model `y = w0 + w1*x`.
* `WeightUpdaterLinear` (`gradient_descent/WeightUpdaterLinear.java`) --
  computes per-sample errors (`target - OutPutCalculator.outPut(weights,
  input)`) over the batch, averages `error * phi[dim]` across the batch
  per weight dimension, then updates
  `weights[i] += learningRate * gradient[i]`. **Batch-gradient-descent
  with a plus sign, not minus** -- this is deliberately signed so that
  `gradient = error * phi` (positive when under-predicting) directly adds
  to the weight, equivalent to the usual `- learningRate * d(loss)/dw`
  form for squared error.
* `OutPutCalculator` (`gradient_descent/OutPutCalculator.java`) -- the
  linear model's forward pass: `sum(phi[i] * weights[i] for i in
  range(nPhis))`.

### CHAPTER -- factory

* `TrainDataLinearFitterFactory` -- a fixed, hand-written 20-point data
  set for `RunnerLinearFitter`: `x` linearly spaced over `[minX, maxX]`
  (via `ListCreatorUtil.createFromStartToEndWithNofItems`), `y` a
  hand-typed noisy roughly-linear series (`4.5+1.0, 4.2+1.0, 5.2+2.0, ...,
  5.0+10.0`) -- i.e. `y ~= x_index + noise`, giving the fitter something
  close to `y = 5 + 1*x_index` to recover (matches
  `TestLinearFitter`'s/`TestWeightUpdaterLinear`'s expected `w0=5.0,
  w1=10.0` fits on their own smaller hand-typed data sets, which use a
  different `x` scale).
* `Radial3dFactory` -- builds a 20x20 grid of 2D `Kernel`s (`N_KERNELS_EACH_DIM=20`,
  `K_SIGMA=0.5`, `sigma = K_SIGMA * (range / (nKernels-1))` per axis, i.e.
  sigma scales with inter-kernel spacing) over `x in [-3,3]`, `y in [0,7]`
  (`LENGTH=50` points each axis), plus the matching `TrainData` for a
  supplied `DoubleBinaryOperator` target function and a raw `double[][]`
  grid-evaluation helper (`createArrayData`) used for heat-map rendering.
* `DataGeneratorNeuralFactory` -- `y = x` training data as ND4J
  `INDArray`s (`Nd4j.linspace`) for the neural-network example -- no
  noise, a trivial identity target.
* `NeuralNetBuilder` -- builds a 2-layer `MultiLayerNetwork` (1-neuron
  dense ReLU layer -> 1-neuron linear output layer, `Adam(lr=0.01)`, MSE
  loss). `buildWillWork()` uses constant weight init `+0.1`;
  `buildWillFail()` uses constant weight init `-0.1` -- **all-negative
  initial weights feeding a ReLU layer means every pre-activation starts
  <= 0, so ReLU outputs (and therefore gradients through the dense layer)
  are stuck at zero from the first forward pass** -- a deliberate,
  educational dead-ReLU failure demo, not a bug.

### PLOTTING -- chapter-scoped, supports the neural example only

(The RBF and linear-fitter runners build their charts inline in the
runner files using `core.plotting_core` directly -- no chapter `plotting`
classes involved for those three examples.)

* `MeasuresOneDimRegressionNeural` (record) -- one training-iteration
  snapshot: `error` (`model.score()`, the MSE loss), `valueLeft`
  (prediction at `EVAL_IN[0]=1.0`), `valueRight` (prediction at
  `EVAL_IN[3]=10.0`) -- **field names "Left"/"Right" refer to x=1 vs
  x=10, not a left/right pair around some center**.
* `MeasuresOneDimRegressionNeuralEnum` -- `LOSS`/`PRED1`/`PRED10`, each
  with a description string and a `MeasuresOneDimRegressionNeural ->
  Double` extractor.
* `NeuralOneDimRegressionRecorder` -- accumulates a
  `List<MeasuresOneDimRegressionNeural>`; `trajectory(measure)` maps the
  list through the enum's extractor.
* `ErrorBandPlotterNeuralOneDimRegression` -- for each requested measure,
  builds `ErrorBandData.of(recorder.trajectory(measure), nWindows)` (from
  `core.plotting_rl.progress_plotting`) and plots it as an error band with
  `X_LABEL="Iteration"`. **This is the exact same moving-average-based
  filtering algorithm as chapter 8's `ErrorBandPlotterParking`** (see
  section 4) -- `ErrorBandData.yDataFiltered()` = moving average of the
  raw trajectory (window length = `series length / nWindows`);
  `errData()` = `abs(yDataFiltered - yData0)`, itself moving-averaged
  again with the same window length. One point per original data point
  (per training iteration), not per window.

### RUNNER -- `src/run/java/ch9` (5 files, see section 3)

### TEST -- `src/test/java/chapters/ch9` (8 files, see section 7)

### CORE dependencies actually used by chapter 9 (see section 4 for translation status)

* `core.nextlevelrl.radial_basis` -- `Kernel`, `Kernels`, `RbfNetwork`,
  `Activations`, `WeightUpdater`, `Weights` (a **second, near-duplicate**
  `Weights` class distinct from `core.foundation.gadget.training.Weights`
  -- see section 10), `TdErrorClipper`, `FastExpNegInput`. Used directly
  by 3 of the 5 runners (`RunnerPlotSingleRbf`,
  `RunnerRadialBasis1dLineOnlyMiniBatch`, `RunnerRadialBasis3dFunction`);
  no chapter-9 wrapper code exists around it at all for those three.
* `core.nextlevelrl.neural` -- only `MultiLayerPrinter.printWeights` is
  used (a `println` dump of each layer's `W`/`b` params, for console
  logging only, called once at the end of
  `RunnerTrainerNeuralOneDimensional`); the fuller `Dl4JNetFitter`/
  `Dl4JUtil`/`NetSettings` helpers in this package are **not** used by
  chapter 9 (only referenced by chapter 12, per `docs/chapter-09.md`).
* `core.foundation.gadget.training` -- `TrainData`, `TrainDataErr`,
  `Weights` (**first** of the two `Weights` classes -- used by
  `LinearFitter`/`WeightUpdaterLinear`/`OutPutCalculator` and their
  tests), `ValueCalculator` (declared in `docs/chapter-09.md` as shared
  here but **not actually referenced by any chapter-9 file** -- confirmed
  by search; likely listed in the doc because the package is shared
  broadly, not because chapter 9 calls it).
* `core.plotting_core` -- `ManyLinesChartCreator`,
  `ScatterWithLineChartCreator`, `ErrorBandCreator`, `HeatMapChartCreator`,
  `ChartSaver`, `ChartUtility`, `PlotSettings` -- XChart/JFreeChart
  ceremony, used by every runner to render/save plots.
* `core.plotting_rl.progress_plotting` -- `ErrorBandData`,
  `ErrorBandSaverAndPlotter` -- used only by
  `ErrorBandPlotterNeuralOneDimRegression`.
* `core.foundation.config.ConfigFactory` -- resolves chart output paths
  (`pathPicsConfig().ch9()`, and the `ch11()` bug in `RunnerLinearFitter`)
  and plot sizing (`plotConfig()`), used by all five runners.
* `core.foundation.gadget.timer.CpuTimer` -- elapsed-time logging in
  `LinearFitter`/`RunnerRadialBasis3dFunction`/
  `RunnerTrainerNeuralOneDimensional`; diagnostic only.
* `core.foundation.util.collections.*` (`ListCreatorUtil`,
  `ArrayCreatorUtil`, `List2ArrayConverterUtil`, `Array2ListConverterUtil`,
  `ListUtil`) and `core.foundation.util.rand.RandUtil` -- Java glue/array
  utilities (linspace-style list/array builders, list<->array conversion,
  element-wise list arithmetic, `randomIndices` for without-replacement
  sampling); replace with idiomatic Python/NumPy per `CLAUDE.md`, not a
  1:1 port (see section 4).
* Deeplearning4j / ND4J (`MultiLayerNetwork`, `NeuralNetConfiguration`,
  `DenseLayer`, `OutputLayer`, `Adam`, `INDArray`, `Nd4j`,
  `ListDataSetIterator`, `DataSet`) -- an entire external Java ML
  framework, used only by `RunnerTrainerNeuralOneDimensional` and its
  factory/plotting support. See section 4/10 -- this is the chapter's
  biggest translation risk.

## 3. Runnable examples

* **`RunnerLinearFitter`** (`src/run/java/ch9/RunnerLinearFitter.java`) --
  `N_ITEMS_LINE=100, LEARNING_RATE=0.1, N_EPOCHS=100, MIN_X=0.0, MAX_X=5.0,
  BATCH_SIZE=1` (comment: "1 or 5"). Builds the 20-point data set via
  `TrainDataLinearFitterFactory.getTrainData(MIN_X, MAX_X)`, a
  bias+identity `PhiExtractor`, fits via
  `LinearFitter.of(data, phiExtractor, LEARNING_RATE)
  .fitAndReturnErrorPerEpoch(N_EPOCHS, BATCH_SIZE)`, logs elapsed time,
  then plots (a) a scatter of the raw data plus the fitted line evaluated
  at 100 points across `[MIN_X, MAX_X]`, and (b) the per-epoch mean
  absolute error curve. **Saves both charts under `pathPicsConfig().ch11()`**
  (the documented bug, section 10) with filenames
  `"scatterAndLine" + BATCH_SIZE` / `"errorChart" + BATCH_SIZE`.

* **`RunnerPlotSingleRbf`** (`src/run/java/ch9/RunnerPlotSingleRbf.java`)
  -- no chapter-9 factory; builds three single-kernel `RbfNetwork`s
  directly (`SIGMAS = [0.5, 1.0, 2.0]`, `nKernels=1`, kernel centered at
  `MAX_X=3.0` in every case, `MIN_X=-3.0`), sets each network's single
  weight to `MAX_Y=1.0`, and plots the (un-normalized -- single kernel, so
  normalization would just return 1.0 everywhere) activation curve
  `outPutNoNormalizeListIn` over 50 points in `[-3, 3]` for all three
  sigmas on one chart. Illustrates how sigma widens/narrows the Gaussian
  bump. Purely a visualization utility -- no training.

* **`RunnerRadialBasis1dLineOnlyMiniBatch`**
  (`src/run/java/ch9/RunnerRadialBasis1dLineOnlyMiniBatch.java`) -- builds
  an `RbfNetwork` with `N_KERNELS=6` evenly spaced over `[0, MAX_X=10]`,
  `SIGMA = 0.5*(MAX_X/(N_KERNELS-1))`, `LEARNING_RATE=0.1`. Training data:
  `BATCH_SIZE=10` points, `x` linear in `[0,10]`, `y` linear in `[0,
  MAX_Y=10]` (i.e. the target is literally `y = x`, a straight line).
  Fits with `rb.fit(data, N_FITS=1000)` (every point used every fit --
  `fit(TrainData, int nFits)` does not sub-batch internally, "MiniBatch"
  in the name refers to the training-set size of 10 being small, not to
  per-fit sub-sampling). Plots (a) the fitted correlation curve (RBF
  output vs. a 100-point reference line) and (b) the learned per-kernel
  weight against each kernel's center coordinate.

* **`RunnerRadialBasis3dFunction`**
  (`src/run/java/ch9/RunnerRadialBasis3dFunction.java`) -- 2D RBF fit.
  Target function `f(x,y) = 10*sin((pi/3)*x*(7-y))`. Builds a 400-kernel
  (20x20) `RbfNetwork` via `Radial3dFactory`, `LEARNING_RATE=0.9`, fits
  with `N_FITS=500`, then renders two heat maps side by side conceptually
  (two separate `showAndSaveData` calls): the reference function's
  `50x50` grid evaluation, and the fitted network's grid evaluation
  (`rbfn.outPutListIn(...)` per grid cell).

* **`RunnerTrainerNeuralOneDimensional`**
  (`src/run/java/ch9/RunnerTrainerNeuralOneDimensional.java`) -- trains
  `NeuralNetBuilder.buildWillWork()` on `y=x` data (`N_SAMPLES=100`,
  `x in [0,10]`) for `N_ITER=100` full passes over the data
  (`BATCH_SIZE=10` mini-batches via `ListDataSetIterator`, `iterator.reset()`
  each outer iteration so every "iteration" is a full epoch, despite the
  loop variable being named like an iteration count), logging every 10th
  iteration's predictions at `EVAL_IN=[1.0, 5.0, 7.5, 10.0]`. Records one
  `MeasuresOneDimRegressionNeural` snapshot per outer iteration (`error =
  model.score()` = MSE after that iteration's fit; `valueLeft`/`valueRight`
  = predictions at `x=1` and `x=10`, i.e. `EVAL_IN[IDX_IN1=0]` and
  `EVAL_IN[IDX_IN10=3]`). After training: plots the fitted correlation
  curve (network output vs. `x=identity` reference over 100 points),
  plots LOSS/PRED1/PRED10 error bands via
  `ErrorBandPlotterNeuralOneDimRegression` (`N_WINDOWS=10`), and prints
  the learned weights/biases via `MultiLayerPrinter`. A code comment
  explicitly documents that swapping in
  `NeuralNetBuilder.buildWillFail()` demonstrates the dead-ReLU training
  failure (loss stays flat, predictions never move off their initial
  value) -- this is not exercised by default, only noted as something a
  reader can try.

## 4. Required core dependencies

### Already translated in `src/core/` -- reuse, but note gaps

* `src/core/gadget/training/train_data.py` (`TrainData`) -- **present but
  incomplete for chapter 9's needs.** It already has `add_list_in`,
  `n_samples`, `is_empty`, `input_as_list`, `output`. **Missing**, and
  needed by `LinearFitter`/`WeightUpdaterLinear`/`RbfNetwork`:
  `create_batch(k)` (sample `k` **unique indices without replacement**
  out of `n_samples` -- confirmed by `RandUtil.randomIndices` using a
  `HashSet`, section 6 -- not sampling with replacement, and not a
  contiguous slice) and `inputs_as_list_list()` (all inputs as a list of
  lists, used by `LinearFitter.fitAndReturnErrorPerEpoch`'s full-data-set
  error calculation). Both are small additions on top of the existing
  class, not a rewrite.
* `src/core/util/math_util.py` (`clip`) -- matches `MathUtil.clip`, needed
  transitively by `TdErrorClipper` (though see below -- `TdErrorClipper`
  is effectively inert for every chapter-9 use).
* `src/core/gadget/cond/counter.py` (`Counter`) -- matches
  `core.foundation.gadget.cond.Counter`, needed transitively by
  `TdErrorClipper`.
* `src/core/gadget/math/moving_average.py` (`MovingAverage`) -- exact
  match for `core.foundation.gadget.math.MovingAverage`, the primitive
  `ErrorBandData`'s filtering is built on. No new math helper needed here.

### Missing -- must be added to `src/core/`

* **`core.foundation.gadget.training.Weights`** -- no Python equivalent
  exists yet (confirmed: no `weights.py` anywhere under
  `src/core/gadget/training/`, and no chapter has needed a mutable
  fixed-length weight vector before -- chapters 2-8's tabular
  value-function memories are dict-based, not vector-of-doubles). A
  small class/wrapper around a `list[float]` (`all_zero(size)`,
  `all_with_value(size, value)`, `get`/`set`, `size`) is needed. **Java
  has two near-duplicate `Weights` classes** (`core.foundation.gadget.training.Weights`,
  used by the linear fitter, and `core.nextlevelrl.radial_basis.Weights`,
  used by `RbfNetwork` -- see section 10) -- a Python port should
  consider unifying them into one `src/core/gadget/training/weights.py`
  class reused by both the linear-fitter and RBF code, since the two
  Java classes differ only in how `all_with_value` supplies its fill
  value (a literal vs. a `DoubleSupplier`) and in whether `get_array()`
  returns the live backing array or a defensive copy.
* **`core.foundation.gadget.training.TrainDataErr`** -- no Python
  equivalent exists. In Java it is a thin delegating wrapper around
  `TrainData` that relabels `outputs` as `errors`; a Python port could
  either add an equally thin wrapper, or (more idiomatically) just reuse
  the same `TrainData`-shaped structure and rename at the call site --
  either is defensible, but *some* representation of "per-sample errors
  paired with inputs" is needed since `WeightUpdaterLinear` and
  `core.nextlevelrl.radial_basis.WeightUpdater` both consume it.
* **`core.nextlevelrl.radial_basis`** (entire package: `Kernel`, `Kernels`,
  `RbfNetwork`, `Activations`, `WeightUpdater`, `Weights`, `TdErrorClipper`,
  `FastExpNegInput`) -- **not translated at all yet**; this is the single
  largest chunk of new core code chapter 9 needs, and per
  `docs/chapter-09.md` it is explicitly reused later by chapters 11 and
  14 (and chapter 11's own kernel-plotting runner), so it belongs in
  `src/core/`, not under `src/chapters/ch9/`. Behavior to preserve exactly
  (see section 6 for the precise formulas): Gaussian kernel activation
  with a gamma/sigma relationship, sum-normalization across kernels with
  an epsilon guard for near-zero activation sums, and a
  batch-gradient-descent weight update per kernel driven by
  activation-weighted error. `FastExpNegInput`'s lookup-table
  approximation of `exp(x)` for `x <= 0` is a **pure performance
  optimization with no behavioral difference worth preserving in
  Python** -- NumPy's `exp` is fast enough; a Python port should just
  call `math.exp`/`np.exp` directly and can skip porting
  `FastExpNegInput` as a distinct class (note this as a deliberate,
  documented simplification, not a silent behavior change, since the
  lookup table is a bounded-error approximation of the true exponential
  -- using the exact function is strictly more accurate, not a
  regression).
* **`core.foundation.gadget.math.Accumulator`** -- needed by
  `RbfNetwork.lossCalculator` (`add`/`value`/`reset`, a running sum of
  absolute clipped errors, divided by kernel count in `loss()`). Chapter
  8's analysis flagged this same class as optional/trivial and chapter
  8's Python port chose a plain float field instead of porting
  `Accumulator` (see `src/chapters/ch8/domain/trainer/training_stats.py`).
  Since chapter 9 is a second, independent user of the identical
  two-line running-sum pattern (inside `RbfNetwork` this time, a *core*
  class rather than chapter-scoped), promoting a minimal
  `src/core/gadget/math/accumulator.py` is now better motivated than it
  was for chapter 8 alone -- but it remains a small judgment call for the
  core-converter, not a hard requirement (`RbfNetwork.loss()` is not
  called by any of the five chapter-9 runners or tests, only defined --
  confirmed by search -- so this is genuinely low-stakes either way).
* **`core.plotting_rl.progress_plotting.ErrorBandData` (moving-average
  variant)** -- **not the same thing as** the already-translated
  `src/core/plotting_rl/error_band_plotter.py` (`plot_error_band`), which
  implements the mean+/-std-over-a-swept-x-axis algorithm used by
  chapters 6/7's hyperparameter sweeps -- a different algorithm entirely.
  The moving-average error-band algorithm chapter 9 actually needs
  **already exists as chapter-8-local code**:
  `src/chapters/ch8/plotting/error_band_plotter_parking.py`
  (`plot_error_band_parking` / `_filter`) implements exactly this
  filtering (moving average of the signal, then moving average of
  `abs(filtered - raw)`, same window-length formula
  `max(1, len(y)//n_windows)`). Chapter 9 is now a **second** chapter
  needing the identical algorithm on a different data shape (loss/
  prediction trajectories instead of reward/occupancy trajectories) --
  this is a good candidate to promote into
  `src/core/plotting_rl/` as a generic `plot_error_band_moving_average(...)`
  helper reused by both chapters, rather than duplicating
  ch8's function verbatim into `chapters/ch9/plotting/`. Flag this as a
  recommendation for the core-converter/chapter-converter step, not
  something java-analyzer should decide unilaterally.

### Not needed (Java-only, no Python equivalent required)

* `core.foundation.config.ConfigFactory`/`PathAndFile`/`PlotConfig`/
  `PathPicsConfig` -- per ch2-ch8 precedent, Python plotting functions
  return `Axes`/`Figure` and the runner optionally calls
  `plt.savefig(...)`/`plt.show()`.
* `core.plotting_core` (`ManyLinesChartCreator`, `ScatterWithLineChartCreator`,
  `ErrorBandCreator`, `HeatMapChartCreator`, `ChartSaver`, `ChartUtility`) --
  XChart/JFreeChart ceremony; translate to matplotlib
  (`ax.plot`/`ax.scatter`/`ax.fill_between`/`ax.imshow` or
  `ax.pcolormesh` for the 2D heat maps).
* `core.foundation.gadget.timer.CpuTimer` -- diagnostic logging only; use
  `time.perf_counter()` inline if wanted, per ch8 precedent.
* `core.foundation.util.collections.*` (`ListCreatorUtil`,
  `ArrayCreatorUtil`, `List2ArrayConverterUtil`, `Array2ListConverterUtil`,
  `ListUtil`) and `core.foundation.util.rand.RandUtil` -- replace with
  NumPy (`np.linspace` for the various `createFromStartToEndWithNofItems`/
  `createArrayFromStartAndEndWithNofItems` calls) and
  `random.sample(range(n), k)` for `randomIndices`' without-replacement
  sampling, matching the idiom already used elsewhere in the translated
  codebase.
* `com.google.common.base.Preconditions`, Lombok annotations -- replaced
  by plain `if`/`raise ValueError(...)` and idiomatic dataclasses, as
  elsewhere.

### The Deeplearning4j neural-network stack -- a distinct, harder question

`NeuralNetBuilder`, `DataGeneratorNeuralFactory`, and (indirectly)
`MultiLayerPrinter` depend on Deeplearning4j/ND4J -- a full Java neural
network framework with automatic differentiation and an Adam optimizer.
**No chapter translated so far (2-8) has needed a trainable neural
network**, so there is no established Python pattern to follow yet
(chapter 12's inverted-pendulum agent is the other DL4J consumer per
`docs/chapter-09.md`, but chapter 12 has not been analyzed/translated).
This is flagged as a risk for the translation step (section 10), not
resolved here: the two realistic options are (a) a small
NumPy-hand-rolled single-hidden-layer network implementing forward pass +
manual backprop + Adam, mirroring the exact architecture (1 dense ReLU
neuron -> 1 linear output neuron) so the dead-ReLU failure demo still
works identically, or (b) a lightweight, already-common Python ML
dependency (e.g. plain NumPy gradient descent is likely preferable to
adding a new framework dependency like PyTorch just for a 2-neuron demo
network, per `CLAUDE.md`'s general preference for standard-library/
NumPy/Matplotlib simplicity). This decision should be made explicitly by
whoever translates this runner, not silently defaulted.

## 5. Architecture / dependency flow

Three independent flows, none sharing chapter-9-local domain code with
each other (confirmed by `docs/chapter-09.md`: "chapter 9 does not use a
`domain`/`implem` split"):

```
run (RunnerLinearFitter)
  -> factory (TrainDataLinearFitterFactory)
  -> gradient_descent (PhiExtractor -> WeightUpdaterLinear -> LinearFitter -> OutPutCalculator)
    -> core.foundation.gadget.training (TrainData, TrainDataErr, Weights)
  -> core.plotting_core (ScatterWithLineChartCreator, ManyLinesChartCreator, ChartSaver)
```

```
run (RunnerPlotSingleRbf / RunnerRadialBasis1dLineOnlyMiniBatch / RunnerRadialBasis3dFunction)
  -> factory (Radial3dFactory, 2D case only) or built inline in the runner
    -> core.nextlevelrl.radial_basis (Kernel, Kernels, RbfNetwork, Activations, WeightUpdater, Weights, TdErrorClipper)
      -> core.foundation.gadget.training (TrainData, TrainDataErr)
  -> core.plotting_core (ManyLinesChartCreator / HeatMapChartCreator, ChartSaver)
```

```
run (RunnerTrainerNeuralOneDimensional)
  -> factory (DataGeneratorNeuralFactory, NeuralNetBuilder)
    -> Deeplearning4j MultiLayerNetwork.fit(...)  [no RL code involved]
  -> plotting (NeuralOneDimRegressionRecorder, ErrorBandPlotterNeuralOneDimRegression)
    -> core.plotting_rl.progress_plotting (ErrorBandData, ErrorBandSaverAndPlotter) -> core.plotting_core
  -> core.nextlevelrl.neural (MultiLayerPrinter, console-only)
```

Unlike chapters 2-8, there is **no trainer/agent/environment layer at
all** -- every runner directly builds a fitter/network and calls
`fit(...)`/`train`-equivalent methods on it; there is nothing resembling
`core.gridrl` or a `TrainerXxx.train()` episodic loop anywhere in this
chapter.

## 6. Behavior that must be preserved

**Linear-fitter gradient descent** (`WeightUpdaterLinear.updateWeights`):
for a batch of samples,
```
error[i]      = target[i] - dot(phi(input[i]), weights)
gradient[d]   = mean_i( error[i] * phi(input[i])[d] )   # average over the BATCH, not the full data set
weights[d]   += learningRate * gradient[d]              # PLUS, not minus -- see section 2
```
`fit(nEpochs, batchSize)` calls this once per epoch, each time drawing a
**fresh random batch without replacement** via `data.createBatch(batchSize)`
(`RandUtil.randomIndices` -- a `HashSet<Integer>` built by rejection
sampling until it has `batchSize` distinct indices in `[0, nSamples)`;
order within the batch does not affect the result since the gradient is a
plain average, so a Python `random.sample(range(n), k)` without any
sorting is behaviorally equivalent). With `batchSize == nSamples` this
degenerates to full-batch gradient descent every epoch (every sample used,
just possibly not in original order).

**Full-data-set error-per-epoch is recorded *before* that epoch's
update**, using the current weights against `data.outputs()` as the
reference (`getErrAvg` inside `fitAndReturnErrorPerEpoch`) -- so the
returned `errors` list's first entry is the error of the untrained
(all-zero) weights, and the list has exactly `nEpochs` entries, not
`nEpochs + 1`.

**RBF kernel activation and normalization** (`Kernel.activation`,
`Kernels.getActivationOfSingleInput`):
```
gamma          = 1 / (2 * sigma^2)                       # per-dimension
activation(x)  = exp( -sum_d( gamma_d * (x_d - center_d)^2 ) )
```
then, across all kernels for one input, **sum-normalize** unless the
caller explicitly asked for the un-normalized variant
(`getActivationOfSingleInputNoNormalize`, used only by
`RunnerPlotSingleRbf`'s single-kernel activation-curve plot, where
normalization would trivially always yield 1.0 and hide the sigma
effect): `normalized[i] = activation[i] / sum(activations)`, **except**
when `sum(activations) < EPS (1e-6)`, in which case
`normalized[i] = activation[i] / (sum + EPS)` instead (avoids exact
division-by-zero for inputs far from every kernel center, at the cost of
a slightly different scaling right at that boundary -- preserve this
two-branch behavior exactly, not just a naive `sum + epsilon` applied
unconditionally, since the two branches use different denominators).

**RBF weight update** (`WeightUpdater.updateWeights`, structurally
identical to the linear fitter's but per-kernel-activation instead of
per-feature-phi):
```
gradient[k]   = mean_i( error[i] * activation[i][k] )
weights[k]   += learningRate * gradient[k]
```
`RbfNetwork.fit(data, nFits)` calls `fit(TrainData)` (compute errors over
the **entire supplied `TrainData`**, not a sub-batch -- there is no
mini-batch sampling inside `RbfNetwork.fit`, unlike `LinearFitter.fit`)
exactly `nFits` times, resetting `lossCalculator` once at the start (not
per fit). Each inner `fit(TrainData)` call: computes raw errors, clips
them via `TdErrorClipper.clip` (bound = `Double.MAX_VALUE` for every
ch9 usage of `RbfNetwork.of(kernels, learningRate, nDim)`, i.e. **clipping
is a no-op for every chapter-9 runner and test** -- it only becomes
active with the other `RbfNetwork.of(..., errorBound, ...)` overload,
which chapter 9 never calls), accumulates `sum(abs(clippedErrors))` into
`lossCalculator`, then updates weights from the clipped errors.

**Deliberate ReLU dead-weight failure mode**
(`NeuralNetBuilder.buildWillFail`): both the dense and output layers are
initialized with the **same constant, negative** weight (`-0.1`) via
`WeightInitConstant`. Since the dense layer's activation is ReLU and
every initial pre-activation is therefore <= 0 (constant negative weight
times a non-negative `x in [0,10]` input, plus no bias term configured
beyond the layer's own weights), the layer's output -- and gradient --
is stuck at exactly zero from the very first forward pass, so training
makes no progress at all (loss and predictions stay flat for the entire
run). This is the concrete mechanism a Python reimplementation (if
hand-rolled per section 4's option (a)) must reproduce to keep the demo
meaningful: a negative-constant-initialized ReLU network must be provably
untrainable by the same mechanism, not merely "trains slower."

**`RunnerLinearFitter` writes its output charts to the wrong configured
path** (`ConfigFactory.pathPicsConfig().ch11()` instead of `.ch9()`,
confirmed at `RunnerLinearFitter.java` lines 58 and 61) -- report this
as a Java inconsistency per the `java-analyzer` mandate; a Python port's
runner should save chapter 9's linear-fitter output under a chapter-9
picture path, not literally reproduce the cross-chapter mix-up.

## 7. Existing Java tests

* `TestPhiExtractor.java` -- constructor/`of`/`empty()`, `nPhis()` counts
  functions, `getPhi(input, idx)` applies the correct function at each
  index, both via the list-constructor and the `empty()` +
  `addFunction(...)` builder style.
* `TestOutPutCalculator.java` -- dot-product output for nonzero weights,
  all-zero weights (output 0), and a bias-plus-identity feature set
  applied to a single-element input.
* `TestWeights.java` (tests `core.foundation.gadget.training.Weights`) --
  `allZero(5)` gives 5 zeros; `allWithValue(5, 2.5)` gives 5 copies of
  2.5; `get`/`set` round-trip; `size()`.
* `TestWeightUpdaterLinear.java` -- 100 iterations of
  `updateWeights(fullData, weights)` (batch = whole 5-point data set
  every call, i.e. deterministic full-batch gradient descent, no
  `createBatch` involved) starting from all-zero weights converges to
  `w0~=5.0, w1~=10.0` within `0.1` on a small 5-point hand-typed data set
  (`y = 5 + 10*x` plus noise).
* `TestLinearFitter.java` -- same 5-point data set and expected `(5.0,
  10.0)` convergence, exercised through `LinearFitter.fit(100, 1)`
  (batch size 1 -- stochastic per-epoch sampling, still converges within
  the same `0.1` tolerance) and `fit(100, nSamples)` (full-batch);
  additionally checks `calcOut`/`calcOutputs` against the expected linear
  values at `x=0.1` and `x=0.8` after fitting.
* `TestKernels.java` -- `empty()` has size 0; `addKernel`/`get` round-trip
  by reference equality; `addKernelsWithCentersAndSigmas` adds the right
  count; `getActivationOfSingleInputNoNormalize` produces a higher
  activation for the kernel whose center is closer to the input, and the
  first kernel's raw activation matches `Kernel.activation(...)` computed
  independently.
* `TestActivations.java` -- `of(n, dim)`/`empty(dim)` size accounting;
  `calculateActivations(data, kernels)` populates per-sample activation
  arrays without asserting exact values (only non-null/shape checks).
* `TestRbfNetwork.java` -- a 2-kernel, 2-point regression
  (`x=0.0 -> y=1.0`, `x=1.0 -> y=2.0`, one kernel centered at each point,
  `sigma=1.0`, `learningRate=0.5`) converges after `nFits=1000` full-batch
  fits to within `0.01` of both target outputs -- **the chapter's only
  regression test proving `RbfNetwork.fit` actually converges**, worth
  porting with the same tolerance/iteration count since it is the
  closest thing chapter 9 has to an end-to-end correctness check on the
  RBF machinery.

No Java test exists for `NeuralNetBuilder`, `DataGeneratorNeuralFactory`,
`MultiLayerPrinter`, `TrainDataLinearFitterFactory`, `Radial3dFactory`, or
any of the chapter-9 `plotting` classes, and none of the five runners has
a dedicated smoke test in `src/test/java/chapters/ch9` (unlike chapter 8's
`TestCorrectPolicyWhenTrained`, chapter 9 has no full-runner-scale
regression test at all).

## 8. Plotting behavior

**Linear-fitter scatter + fit line** (`RunnerLinearFitter`'s
`getScatterWithLineChartCreator`) -- x-axis = input `x` (unlabeled
explicitly, implicit range `[MIN_X, MAX_X] = [0, 5]`); one **scatter**
series of the 20 raw training points, one **line** series of the fitted
model evaluated at 100 evenly spaced points across the same range. Shows
how well the straight line fits the noisy data.

**Linear-fitter per-epoch error curve** (`getLineChartCreator`) -- x-axis
= epoch index (`1..N_EPOCHS`, label "Iteration"); y-axis = mean absolute
error over the *entire* data set at the *start* of that epoch (label
"Loss"); single unlabeled ("Error") line, legend disabled. Should be
monotonically decreasing (or noisy-decreasing for `batchSize=1`) toward
some floor as the linear fit converges.

**Single-RBF-kernel activation curve** (`RunnerPlotSingleRbf`) -- x-axis
= input value over `[-3, 3]` (implicit); y-axis = "Activation"
(explicitly labeled); **three series**, one per `sigma in {0.5, 1, 2}`,
each the un-normalized Gaussian bump of a single kernel centered at
`x=3`. Demonstrates visually that larger sigma gives a wider, flatter
bump.

**RBF 1D mini-batch fit** (`RunnerRadialBasis1dLineOnlyMiniBatch`) --
two separate charts: (a) **correlation chart** -- x-axis = input over
`[0,10]` (100 points); y-axis unlabeled numerically but represents
target-vs-fit; two series, "Ref" (the true `y=x`-scaled-to-`[0,10]` line)
and the RBF network's prediction ("RBF"), both drawn as lines over the
same 100-point grid, so overlap quality is the visual signal. (b)
**kernel-weight chart** -- x-axis = each of the 6 kernel centers; y-axis
= "w" (the learned weight at that kernel), scatter-style points, legend
disabled -- shows how the learned per-kernel weight varies with position
along the fitted line.

**RBF 2D fit** (`RunnerRadialBasis3dFunction`) -- two **heat maps**
(not a single chart), each a `50x50` grid over `x in [-3,3]`, `y in
[0,7]`: "Reference HeatMap" (the true `f(x,y)=10*sin((pi/3)x(7-y))`
surface) and "RBF HeatMap" (the trained 400-kernel network's
reconstruction over the same grid). Visual side-by-side comparison of
target vs. learned surface is the point; no numerical residual/error
heat map is produced.

**Neural-network correlation curve**
(`RunnerTrainerNeuralOneDimensional.getChartCorrelation`) -- x-axis =
input over `[0,10]` (100 points); two lines, "Ref." (`y=x` identity) and
"Neural prediction", overlaid the same way as the RBF 1D correlation
chart -- the recurring "reference line vs. learned line" pattern used
across all three RBF/neural fitting examples in this chapter.

**Neural-network LOSS/PRED1/PRED10 error bands**
(`ErrorBandPlotterNeuralOneDimRegression`, x-axis label "Iteration",
`N_WINDOWS=10`) -- three separate charts, one per measure: LOSS (the
MSE score trajectory over the 100 training iterations, moving-average
smoothed with the same "error band = abs(smoothed - raw), itself
smoothed again" construction as chapter 8's training-progress plots,
section 4), PRED1 (predicted `y` at `x=1` over training -- should trend
toward `1.0` if training succeeds), PRED10 (predicted `y` at `x=10` over
training -- should trend toward `10.0`). One point per training
iteration (100 points), not per window. If a Python port later exercises
the deliberate-failure path (`buildWillFail`), these same three curves
should visibly stay flat near their initial (wrong) values -- that flat
trace *is* the demonstration.

All chapter-9 plots read straight off freshly computed model
inputs/outputs (no tabular value-function heat map, no policy overlay,
no action-selection visualization anywhere in this chapter -- unlike
chapters 4/6/7/8's grid/agent-memory plots).

## 9. Suggested Python files

New core files (shared, since `core.nextlevelrl.radial_basis` and the
gradient-descent training types are reused by later chapters per
`docs/chapter-09.md`):

```
src/core/gadget/training/weights.py        # Weights (unify the two near-duplicate Java classes, section 4/10)
src/core/gadget/training/train_data.py     # EXTEND existing file: create_batch(k), inputs_as_list_list()
src/core/gadget/training/train_data_err.py # TrainDataErr-equivalent, or fold into train_data.py (judgment call)
src/core/nextlevelrl/radial_basis/
  kernel.py            # Kernel (activation formula, gamma<->sigma)
  kernels.py           # Kernels (collection, normalized/un-normalized activation)
  rbf_network.py        # RbfNetwork (fit/output, uses Weights/TrainData/TrainDataErr)
  weight_updater.py     # WeightUpdater (per-kernel gradient update)
  activations.py        # Activations (per-sample x per-kernel activation cache)
  td_error_clipper.py   # TdErrorClipper (thin; effectively inert for ch9, but shared by ch11/14)
  # FastExpNegInput intentionally NOT ported -- use math.exp/np.exp directly (section 4)
src/core/plotting_rl/error_band_moving_average.py  # optional promotion of ch8's
                                                    # plot_error_band_parking algorithm,
                                                    # generalized for reuse by ch8 and ch9
src/core/gadget/math/accumulator.py         # optional (section 4); RbfNetwork.loss() convenience only
```

New chapter-9 files (mirroring the Java package split):

```
src/chapters/ch9/
  gradient_descent/
    phi_extractor.py       # PhiExtractor
    output_calculator.py   # OutPutCalculator
    weight_updater_linear.py  # WeightUpdaterLinear
    linear_fitter.py       # LinearFitter
  factory/
    train_data_linear_fitter_factory.py   # TrainDataLinearFitterFactory
    radial_3d_factory.py                  # Radial3dFactory
    data_generator_neural_factory.py      # DataGeneratorNeuralFactory (pending section 4/10 decision)
    neural_net_builder.py                 # NeuralNetBuilder (pending section 4/10 decision)
  plotting/
    measures_one_dim_regression_neural.py       # + enum
    neural_one_dim_regression_recorder.py
    error_band_plotter_neural_one_dim_regression.py  # thin wrapper over the promoted/shared moving-average band helper

run/ch9/
  runner_linear_fitter.py
  runner_plot_single_rbf.py
  runner_radial_basis_1d_line_only_mini_batch.py
  runner_radial_basis_3d_function.py
  runner_trainer_neural_one_dimensional.py   # pending section 4/10 decision on the neural-net implementation

tests/chapters/ch9/
  test_phi_extractor.py
  test_output_calculator.py
  test_weight_updater_linear.py
  test_linear_fitter.py
  test_kernels.py
  test_activations.py
  test_rbf_network.py
  test_runner_smoke.py     # per ch4/ch7/ch8 precedent, small workloads (small nFits/nEpochs)

tests/core/
  test_weights.py
  test_train_data.py             # extend for create_batch/inputs_as_list_list if not already covered
```

## 10. Risks and ambiguities

* **The Deeplearning4j neural-network runner has no established Python
  translation pattern** (section 4). This is the single biggest open
  question for this chapter: whether to hand-roll a tiny NumPy network
  (preserves the exact dead-ReLU failure mechanism, no new dependency,
  more code to write and verify) or accept a small ML-library dependency.
  Whichever is chosen, the **essential behavior to preserve** is narrow
  and testable: a 1-neuron ReLU dense layer feeding a 1-neuron linear
  output layer, trained on `y=x`, converging with positive constant
  weight init and provably *not* converging (flat loss, frozen
  predictions) with negative constant weight init. Flag this choice
  explicitly in the translated code rather than silently picking one.
* **Two near-duplicate Java `Weights` classes** (`core.foundation.gadget.training.Weights`
  and `core.nextlevelrl.radial_basis.Weights`) differ only in the
  `allWithValue` overload's fill-value mechanism (literal vs.
  `DoubleSupplier`) and in `getArray()`/`getWeights()`'s
  copy-vs-alias semantics. A Python port unifying them into one class is
  a reasonable, idiomatic simplification (per `CLAUDE.md`'s preference
  against unnecessary duplication) but should be **flagged as a
  deliberate deviation** in the ported code, not silently done, since it
  changes which Java source file a reader would compare a given Python
  class against.
* **`TdErrorClipper` is a no-op for every chapter-9 usage** (`RbfNetwork.of(kernels,
  learningRate, nDim)` always uses `errorBound = Double.MAX_VALUE`) --
  easy to either skip porting entirely (since chapter 9 never exercises
  clipping) or port faithfully anyway (since chapters 11/14 may configure
  a real bound when reusing `RbfNetwork`). Recommend porting it minimally
  now for parity with the shared `core.nextlevelrl.radial_basis` package,
  since chapter 9's tests (`TestRbfNetwork`) exercise `RbfNetwork.fit`
  end-to-end and an absent clipper would require special-casing the
  Python `RbfNetwork.fit` implementation instead.
* **`RunnerLinearFitter`'s `ch11()` output-path bug** (section 2/6) --
  confirmed in source, called out by the chapter's own documentation.
  Report as a genuine Java inconsistency; the Python runner should simply
  save to a chapter-9 output location and the deviation from literal
  Java behavior should be noted in a comment, not silently reproduced as
  if it were intentional.
* **`fitAndReturnErrorPerEpoch`'s error metric is full-data-set mean
  absolute error, computed *before* each epoch's weight update, using a
  *fixed* reference (`data.outputs()`, captured once outside the loop)**
  -- easy to accidentally recompute against a batch instead of the full
  set, or to record the error *after* the update instead of before,
  either of which would silently shift the curve by one epoch or use the
  wrong denominator. Preserve the exact "reference captured once,
  evaluated against current weights before this epoch's `updateWeights`
  call" ordering.
* **`RbfNetwork.fit(data, nFits)` does *not* mini-batch internally** --
  every call to the inner per-fit step uses the *entire* supplied
  `TrainData`, unlike `LinearFitter.fit`, which *does* sub-batch via
  `createBatch`. It would be easy to conflate the two fitters' batching
  behavior when porting them side by side (they share a very similar
  gradient-descent shape and even similarly named `WeightUpdater`
  classes) -- verify against `RbfNetwork.fit`'s actual body (section 6),
  which has no `createBatch` call anywhere.
* **`core.foundation.gadget.training.ValueCalculator`** is listed by
  `docs/chapter-09.md` as one of chapter 9's shared dependencies but is
  **not actually referenced by any chapter-9 source file** (confirmed by
  search across `chapters/ch9`) -- likely a documentation overstatement
  based on the package being shared broadly rather than chapter-9-specific
  usage. No action needed for chapter 9 (it is already translated at
  `src/core/gadget/training/value_calculator.py` from an earlier
  chapter's work in any case), but do not treat its presence in the doc
  as evidence chapter 9 itself calls it.
* **No full-runner regression test exists in Java for chapter 9**
  (section 7) -- unlike chapter 8's `TestCorrectPolicyWhenTrained`, there
  is nothing pinning down expected end-to-end output for any of the five
  runners. `TestRbfNetwork`'s 1000-fit, 2-point convergence test and
  `TestLinearFitter`/`TestWeightUpdaterLinear`'s 100-epoch convergence
  tests are the closest things to regression coverage and should be
  ported faithfully with their existing tolerances; beyond that, a
  Python-only smoke test for each runner (small `nFits`/`nEpochs`, per
  `CLAUDE.md`'s runner-smoke-test guidance) is a reasonable *addition*,
  not a literal translation of anything in Java.
