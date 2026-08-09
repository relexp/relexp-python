# Chapter 2 Analysis (Java -> Python)

## 1. Chapter purpose

Chapter 2 demonstrates the simplest possible "learning" mechanism in the
book: a tabular (bucketed) memory updated toward a target value with a
fixed-learning-rate delta rule:

```
memory[bucket] += learningRate * (target - memory[bucket])
```

There is no agent, environment, state, action, or episode concept here —
just direct supervised fitting of scalar/tabular values. Two usages are
built on the same underlying fitter:

* fitting a single scalar value toward a fixed target, for several
  learning rates, to visualize convergence speed;
* fitting a 1-D function (a sigmoid) sampled at random points, using a
  bucketed/discretized memory over a bounded range.

RL concepts demonstrated: fixed learning-rate value updates (delta rule),
tabular/discretized function approximation, and the tradeoff between
learning rate and convergence speed/stability — a warm-up for the
temporal-difference-style updates used in later chapters.

## 2. Relevant Java files

All paths relative to `C:\JavaCode\relexp-java`.

**CHAPTER — domain** (`src/main/java/chapters/ch2/domain`)
* `fitting/FittingParameters.java` — record: learningRate, nofIterations, defaultMemoryValue, range, deltaX, margin. Has `getXList(nPoints)` helper.
* `fitting/TabularMemory.java` — `Map<Integer, Double>` keyed by bucket index, `read`/`write`/`size`, default value for unseen buckets.
* `fitting/MemoryFitterI.java`, `fitting/FitterFunctionI.java` — interfaces (`fit`, `read`, `getMemory`).
* `fitting/MemoryFitterOutput.java` — the actual delta-rule fitter: for each sample, finds bucket via `BucketFinder`, computes `error = out - memory.read(bucket)`, writes `memory.read(bucket) + learningRate * error`. Logs (severe) if a value falls outside the bucket range instead of raising.
* `parameter_fitting/LearningRateFittingResults.java` — record wrapping `Map<Double, List<Double>>`: learning rate -> sequence of fitted values over iterations.

**CHAPTER — impl** (`src/main/java/chapters/ch2/impl`)
* `parameter_fitting/FitterSingleParameter.java` — wraps `MemoryFitterOutput` with a single infinite bucket (`Range.openClosed(-inf, inf)`, bucket size 1) — i.e. effectively one scalar memory cell regardless of input.
* `function_fitting/FitterFunctionOutput.java` — wraps `MemoryFitterOutput` + `FitterOutCalculator`; implements `FitterFunctionI`; `read(List<Double>)` clips inputs to `[-range, range-margin]` before reading.
* `function_fitting/FitterOutCalculator.java` — maps a list of x-values through `MathUtil.clip(x, -range, range-margin)` then `fitter.read(...)`.

**CHAPTER — factory** (`src/main/java/chapters/ch2/factory`)
* `FittingParametersFactory.java` — default params: learningRate=0.1, nofIterations=100, defaultMemoryValue=0.0, range=10.0, deltaX=1.0, margin=0.2.
* `FitterFunctionFactory.java` — builds `FitterFunctionOutput` with a `BucketFinder` over `Range.closed(-range, range)` with bucket size `deltaX`.
* `TrainingResultsGenerator.java` — for each learning rate, builds a `FitterSingleParameter` with `par0.withLearningRate(lr)`, trains against a single sample `(input=[0], target=OUTPUT_TARGET=1.0)` for `nofIterations`, records `fitter.read(0)` after each iteration, and prepends `START_W = 0.0` to the series (so the plotted series has `nofIterations + 1` points: the initial value plus one per iteration).
* `ManyLinesChartCreatorFactory.java` — builds a `ManyLinesChartCreator` with x-axis "Iteration", y-axis "w", x-tick spacing 10, `nItems = nofIterations + 1` (matches the `START_W` prepend above).

**CHAPTER — plotting** (`src/main/java/chapters/ch2/plotting`)
* `SingleParameterFittingPlotter.java` — `addResultToCreator` adds one line per learning rate (named by `Double.toString(learningRate)`) to the `ManyLinesChartCreator`; `saveAndPlot` creates the chart, saves as PNG under `pathPicsConfig().ch2()`, and displays it via `SwingWrapper`.

**CHAPTER — deprecated** (`src/main/java/chapters/ch2/deprecated`) — `FitterFunctionDifferences`, `MemoryFitterErrors`, `RunnerFitterFunctionFromDifferences`. Does **not** compile in the current Java build (references non-existent packages/classes). Per `docs/chapter-02.md`, this should be ignored/not translated.

**RUNNER** (`src/run/java/ch2`)
* `RunnerFitterSingleParameter.java`
* `RunnerSigmoidFunctionFitter.java`
* `RunnerPlotSigma.java`

**TEST** (`src/test/java/chapters/ch2`)
* `TestFitterSingleParameter.java`
* `TestFunctionFitter.java`

## 3. Runnable examples

### RunnerFitterSingleParameter
* Purpose: fit one scalar memory value toward target `1.0` for learning rates `[0.1, 0.2, 0.4, 0.8]` over 51 iterations; plot convergence curves.
* Params: `NOF_ITERATIONS=51`, `FILE_NAME="fitterSingleParameter"`, learning rates `0.1, 0.2, 0.4, 0.8`.
* Flow: `FittingParametersFactory.produceDefault().withNofIterations(51)` -> `ManyLinesChartCreatorFactory.produce(...)` -> `TrainingResultsGenerator.getTrainingResults(...)` -> add one line per LR -> save+show chart.
* Output: PNG chart with x = iteration (0..51), y = fitted scalar `w`, one line per learning rate, legend showing the LR value as a string.

### RunnerSigmoidFunctionFitter
* Purpose: sample 1000 random points `x ~ U(-10, 10)`, `y = sigmoid(x)`; train a bucketed `FitterFunctionOutput` for 1000 epochs (each epoch = one pass over all 1000 samples); plot the fitted curve over 1000 evenly spaced x-values in `[-range, range+margin]`.
* Params: `N_EPOCHS=1000`, `N_POINTS=1000`, `N_SAMPLES=1000`, `FILE_NAME="sigmoid_fitted"`. Uses default `FittingParameters` (range=10, deltaX=1, margin=0.2) — so 20 buckets across the range.
* Note: stochastic — `RandUtil.doubleInInterval` uses `Math.random()` (no seeding), so exact output is not reproducible run-to-run; only the shape/convergence behavior matters.
* Output: PNG chart, x = input value, y = fitted output value approximating sigmoid; x-axis ticks decluttered (`reduceXAxisTicksClutter`, step 2).

### RunnerPlotSigma
* Purpose: reference plot of the *raw* (unfitted) sigmoid function only, no fitting/memory involved.
* Params: `N_POINTS=1000`, `FILE_NAME="sigmoid"`. x-values from `parameters.getXList(1000)` (i.e. `[-range, range+margin]` from default `FittingParameters`).
* Output: PNG chart of `y = sigmoid(x)` for reference/comparison against the fitted version.

## 4. Required core dependencies

None of these exist yet in the Python repo (`src/core` does not exist). All must be translated (or an idiomatic Python equivalent written) as part of this chapter's core-converter step. Keep translations minimal — only what ch2 needs.

* `core.foundation.gadget.math.BucketFinder` — maps a continuous value to a discrete bucket index within a `[min, max]`/`(min, max]` range and bucket size; returns "no match" (Optional in Java) for out-of-range values. Also has `getBucketHalfBucketSizeAbove` (not used by ch2 — can be skipped or included minimally; not required, do not over-translate).
* `core.foundation.gadget.training.TrainData` — simple training-sample container: list of input vectors (`list[float]` per sample) + list of scalar outputs. Needs: `empty()`, `add_list_in(input, output)` (Java `addListIn`), `n_samples()`, `input_as_list(i)`, `output(i)`. (`create_batch`, `clear`, `to_string` not used by ch2 — translate only if trivial/no extra deps; `create_batch` depends on `RandUtil.randomIndices` which ch2 does not use.)
* `core.foundation.util.math.SigmoidFunctionsUtil` — `sigmoid(x) = 1/(1+exp(-x))`; ch2 only needs `sigmoid`, not `derSigmoid` (not used by any ch2 file, but cheap to include for parity).
* `core.foundation.util.math.MathUtil.clip(x, min, max)` — only the double-clip overload is needed by ch2 (`FitterOutCalculator`).
* `core.foundation.util.collections.ListCreatorUtil.createFromStartToEndWithNofItems` — evenly spaced list generator (used by `FittingParameters.getXList` and `RunnerSigmoidFunctionFitter`). This is effectively `numpy.linspace`; consider using `numpy.linspace(...).tolist()` as the idiomatic Python equivalent rather than a literal translation, but preserve the inclusive start/end/nItems semantics (nItems==0 -> empty, nItems==1 -> [start]).
* `core.foundation.util.collections.ListCreatorUtil.createFromStartWithStepWithNofItems(double,...)` — used by `ManyLinesFactory` to build the x-axis (`0, 1, 2, ..., nItems-1`) for the many-lines chart; equivalent to `range(nItems)` cast to float, or `numpy.arange`.
* `core.foundation.util.collections.ListUtil.merge` — used by `TrainingResultsGenerator` to prepend `START_W` to the outputs list; trivial to inline as `[START_W] + outputs` in Python — no need for a dedicated core function unless other chapters need `ListUtil` generally. **Ambiguity/decision point**: CLAUDE.md says avoid unnecessary Java boilerplate; recommend NOT creating a full `ListUtil` port for ch2 alone — use plain Python list ops, but check whether later chapters need a shared `ListUtil`-equivalent before deciding scope of `src/core`.
* `core.foundation.util.rand.RandUtil.doubleInInterval(min, max)` — uniform random double; used by `RunnerSigmoidFunctionFitter`. Equivalent: `random.uniform(min, max)`.
* `core.foundation.util.cond.ConditionalsUtil.executeOneOfTwo` — used only inside `MemoryFitterOutput.fit` to branch bucket-found vs. log-error. This is Java ceremony to avoid an `if/else`; **do not translate this utility** — use a plain Python `if/else` per CLAUDE.md's guidance to avoid unnecessary boilerplate.
* Plotting/config core (`core.foundation.config.PathPicsConfig`, `PlotConfig`, `ConfigFactory`, `core.plotting_core.*`, `core.plotting_rl.chart.*`) — these are Java/XChart-specific chart-building and `.properties`-file config plumbing. Per CLAUDE.md, translate *what the plot represents*, not the XChart API. Recommend a lightweight Python plotting module (e.g. `src/core/plotting` with a small "many lines" helper built on Matplotlib) rather than porting `ManyLinesChartCreator`, `PlotSettings`, `ChartSaver`, `ChartCreatorFactory`, `ChartFactory`, `ChartUtility`, `PathPicsConfig`, `PlotConfig` 1:1. Output directory concept (`pathpic.ch2` -> `pictures/ch2/`) should be preserved conceptually (e.g. a `run/ch2` output folder) but does not need a `.properties`-file config reader translated — a simple constant/pathlib path is idiomatic Python.

### Already translated in Python repo

None. `src/core` does not exist yet in this repo (confirmed via directory listing) — this is the first translation pass. (Note: an old flat `chapters/ch2/...` layout was recently deleted from this repo per repo history; it is not relevant and does not represent existing translated core code.)

## 5. Architecture / dependency flow

```
run (RunnerFitterSingleParameter / RunnerSigmoidFunctionFitter / RunnerPlotSigma)
  -> factory (FittingParametersFactory, FitterFunctionFactory, TrainingResultsGenerator, ManyLinesChartCreatorFactory)
    -> domain (MemoryFitterOutput, TabularMemory, FittingParameters, LearningRateFittingResults)
      -> core (BucketFinder, TrainData, MathUtil.clip, SigmoidFunctionsUtil, ListCreatorUtil, RandUtil)
    -> impl (FitterSingleParameter, FitterFunctionOutput/FitterOutCalculator)
    -> plotting (SingleParameterFittingPlotter, or core chart helpers directly for RunnerSigmoidFunctionFitter / RunnerPlotSigma)
```

Suggested Python mapping (per CLAUDE.md's `src/chapters/chN` + `src/core` layout):

```
src/chapters/ch2/domain/fitting/fitting_parameters.py      (FittingParameters)
src/chapters/ch2/domain/fitting/tabular_memory.py          (TabularMemory)
src/chapters/ch2/domain/fitting/memory_fitter.py           (MemoryFitterOutput; fold Fitter*I interfaces into simple duck-typed functions/Protocols only if useful)
src/chapters/ch2/domain/parameter_fitting/learning_rate_fitting_results.py
src/chapters/ch2/impl/parameter_fitting/fitter_single_parameter.py
src/chapters/ch2/impl/function_fitting/fitter_function_output.py  (fold FitterOutCalculator in, it's a 5-line helper)
src/chapters/ch2/factory/fitting_parameters_factory.py
src/chapters/ch2/factory/fitter_function_factory.py
src/chapters/ch2/factory/training_results_generator.py
src/chapters/ch2/plotting/single_parameter_fitting_plotter.py
src/chapters/ch2/plotting/sigmoid_fitting_plotter.py       (new: for RunnerSigmoidFunctionFitter / RunnerPlotSigma; Java does this inline in the runner + core chart helpers)

src/core/gadget/math/bucket_finder.py
src/core/gadget/training/train_data.py
src/core/util/math/sigmoid.py            (or fold into a small math util module)

run/ch2/runner_fitter_single_parameter.py
run/ch2/runner_sigmoid_function_fitter.py
run/ch2/runner_plot_sigma.py

tests/chapters/ch2/test_fitter_single_parameter.py
tests/chapters/ch2/test_function_fitter.py
tests/core/gadget/test_bucket_finder.py (optional, small)
```

Note: `ManyLinesChartCreatorFactory` (a factory that only wires a generic
`ManyLinesFactory`/chart layer) has no real ch2-specific logic; consider
folding its parameters (x-label "Iteration", y-label "w", tick spacing 10)
directly into `single_parameter_fitting_plotter.py` rather than keeping a
separate factory file, if that reads more idiomatically — but keep the two
files if closely mirroring Java structure is preferred for reader
comparison (CLAUDE.md says keep Java/Python easy to compare; use
judgment, this is not a strict requirement).

## 6. Behavior that must be preserved

* **Delta-rule update**: `memory[bucket] = memory[bucket] + learningRate * (target - memory[bucket])`, applied once per training sample per call to `fit(data)`. `TrainingResultsGenerator` calls `fit` once per iteration with a single-sample dataset, so 1 iteration = 1 update.
* **Bucket semantics**: `BucketFinder.getBucket(value)`: `bucket = floor((value - lower) / bucketSize)`, only valid if `value` is within `range` (Guava `Range.closed`/`Range.openClosed` semantics — closed range `[-r, r]` inclusive of both ends for the function-fitting case; single infinite open-closed range `(-inf, inf]` — effectively unbounded — for the single-parameter case, always bucket 0). Out-of-range values: `MemoryFitterOutput.fit` logs and skips (does not raise); `MemoryFitterOutput.read` raises (`Preconditions.checkArgument`) if the value has no bucket. Preserve this asymmetry (skip-with-log on write vs. hard-fail on read).
* **Default memory value**: unseen buckets return `defaultMemoryValue` (0.0 by default), not an error.
* **`FitterSingleParameter`**: uses a single infinite bucket with `Range.openClosed(-inf, inf)` and bucket size 1 — i.e., regardless of the input value, all samples map to bucket 0. This means the "single parameter" fitter is literally a special case of the bucketed fitter, not a separate implementation — preserve that relationship, don't hardcode a separate scalar-fit routine that could drift from `MemoryFitterOutput`.
* **`TrainingResultsGenerator` series construction**: output series per learning rate = `[START_W(0.0)] + [fitter.read(0) after each of nofIterations updates]`, i.e. length `nofIterations + 1`. The chart's `nItems` must match this (`nofIterations + 1`), as encoded in `ManyLinesChartCreatorFactory` (`NOF_TIME0_ITEMS = 1`).
* **Function fitting clipping**: `FitterOutCalculator.produceOutput` clips x into `[-range, range - margin]` (note: subtracts margin from the *upper* bound only) before reading — this is different from the x-values used to *plot* (which go up to `range + margin`). Preserve this exact asymmetry: plotted x-domain is `[-range, range+margin]`, but values are clamped to `[-range, range-margin]` before lookup.
* **Stochastic sampling** in `RunnerSigmoidFunctionFitter`: unseeded uniform random sampling of x in `[-range, range]`, 1000 samples, 1000 epochs (full passes) — reproduce the *distribution/behavior*, not bit-exact values. Tests do not depend on this randomness (see below); only the runner uses it.
* **Learning rate is not decayed** anywhere in ch2 — it's a fixed constant per fitter instance (unlike later chapters, per the Java `learninggadgets`/learning-rate-decay core package, which ch2 does not use).
* **No agent/environment/policy/state/action/episode/terminal-condition/discount-factor concepts exist in this chapter** — confirm no such translation is needed for ch2 specifically (they appear in later chapters).

## 7. Existing Java tests

* `TestFitterSingleParameter.whenFitted_thenCorrect`: builds `FitterSingleParameter` with default params (`learningRate=0.1`, `range=10`, `deltaX=1`, `defaultMemoryValue=0`), trains 1000 iterations toward target `1.0` from input `0.0`, asserts `fitter.read(0.0) ≈ 1.0` within `TOL=1e-3`. With `learningRate=0.1` this test relies on `(1-0.1)^1000 ≈ 0` converging well within tolerance — deterministic, no randomness.
* `TestFunctionFitter.whenFitted_thenCorrect`: builds `FitterFunctionOutput` via `FitterFunctionFactory.produceOutput(default params)`, trains 1000 iterations on 3 fixed samples `(-10 -> 0.0), (0 -> 0.5), (10 -> 1.0)`, asserts `memory.size() == 3` (three distinct buckets touched) and reads back each of the three points within `TOL=1e-3`. Also deterministic (fixed data, fixed iteration count).

Both tests should be translated near-verbatim; they are the primary regression check for the delta-rule fitter and bucket-finder correctness, and neither depends on unseeded randomness.

## 8. Plotting behavior

* **RunnerFitterSingleParameter chart** ("fitterSingleParameter"): x-axis = "Iteration" (0..51, integer ticks every 10 per `SPACE_BETWEEN_X_TICKS=10`), y-axis = "w" (the fitted scalar value). 4 series, one per learning rate (`0.1, 0.2, 0.4, 0.8`), legend labeled by the LR's string value. Y-axis auto-scaled to data min/max. Educational meaning: higher learning rate converges faster toward the target `1.0` but line shapes show the exponential-decay-of-error convergence pattern; useful to compare convergence speed across rates on one chart.
* **RunnerSigmoidFunctionFitter chart** ("sigmoid_fitted"): x-axis = input value over `[-10, 10.2]` (1000 points), y-axis = fitted output (tabular approximation of sigmoid, 20 buckets of width 1 across `[-10,10]`, plus clipping behavior at edges). Single line. X-axis ticks decluttered (label every other integer). Purpose: show that a coarse tabular/bucketed memory can approximate a smooth nonlinear function via random-sample delta-rule fitting, and that the fit is a step-like/staircase approximation given the bucket granularity (deltaX=1).
* **RunnerPlotSigma chart** ("sigmoid"): x-axis over `[-10, 10.2]` (1000 points), y-axis = true `sigmoid(x)`, single smooth line, no fitting — reference baseline to visually compare against the fitted staircase curve above.
* None of these depend on grid/agent-specific shared plotting infra (`core/plotting_rl` beyond the generic `ManyLinesFactory`/`ChartCreatorFactory` helpers, and `core/plotting_core` generic XY chart helpers). Matplotlib equivalents: `plt.plot` with multiple `ax.plot(...)` calls for the multi-line case (one call per learning rate) and a legend; single `ax.plot` for the sigmoid cases. Preserve axis labels ("Iteration"/"w", generic "x"/"y"), legend (LR values as strings), and the qualitative shape (staircase-like fit vs. smooth true sigmoid) — pixel-level chart styling (fonts, DPI, XChart-specific tick formatting) is not meaningful to preserve.

## 9. Suggested Python files

See section 5 for the full suggested file tree. Summary of new files needed (none exist yet):

* `src/core/gadget/math/bucket_finder.py` — `BucketFinder` class/dataclass with `get_bucket(value) -> int | None`.
* `src/core/gadget/training/train_data.py` — `TrainData` dataclass (inputs: `list[list[float]]`, outputs: `list[float]`) with `empty()`, `add_list_in()`, `n_samples()`, `input_as_list()`, `output()`.
* `src/core/util/math.py` or `src/core/util/sigmoid.py` — `sigmoid(x)` function, and possibly `clip` (or just use Python's `max(min_value, min(x, max_value))` / `numpy.clip` inline where used — CLAUDE.md discourages unnecessary boilerplate wrappers).
* `src/chapters/ch2/domain/fitting/fitting_parameters.py` — `FittingParameters` dataclass with `get_x_list(n_points)`.
* `src/chapters/ch2/domain/fitting/tabular_memory.py` — `TabularMemory` class.
* `src/chapters/ch2/domain/fitting/memory_fitter.py` — `MemoryFitterOutput` class implementing `fit`/`read`.
* `src/chapters/ch2/domain/parameter_fitting/learning_rate_fitting_results.py` — thin wrapper (or just use a plain `dict[float, list[float]]` — evaluate whether a dedicated class adds value; CLAUDE.md discourages pointless wrapper classes, but this one carries meaning — `add`/`get_outputs` — so keeping a small class/dataclass is reasonable).
* `src/chapters/ch2/impl/parameter_fitting/fitter_single_parameter.py`.
* `src/chapters/ch2/impl/function_fitting/fitter_function_output.py` (with `FitterOutCalculator` logic folded in as a private helper/function).
* `src/chapters/ch2/factory/fitting_parameters_factory.py`, `fitter_function_factory.py`, `training_results_generator.py`.
* `src/chapters/ch2/plotting/single_parameter_fitting_plotter.py` — Matplotlib figure builder returning `Figure`/`Axes` per CLAUDE.md's plotting guidance (testable).
* `src/chapters/ch2/plotting/sigmoid_fitting_plotter.py` — for the sigmoid runners (fitted vs. true sigmoid); no direct Java class counterpart (Java builds these inline in the runners + generic `ChartFactory`), so this is a new file that consolidates the Java runners' inline chart-building code into a testable plotting function, consistent with CLAUDE.md's preference for plotting functions returning figure/axes objects.
* `run/ch2/runner_fitter_single_parameter.py`, `run/ch2/runner_sigmoid_function_fitter.py`, `run/ch2/runner_plot_sigma.py`.
* `tests/chapters/ch2/test_fitter_single_parameter.py`, `test_function_fitter.py` (translate the two Java tests near-verbatim).

## 10. Risks and ambiguities

* **`ConditionalsUtil`, generic `ListUtil`, full `RandUtil`, Guava `Range`**: these are Java-ceremony utilities papering over things Python does natively (`if/else`, list slicing/concatenation, `random.uniform`, plain tuple/interval checks). Recommend translating only the minimal core surface ch2 actually needs (see section 4) rather than 1:1 porting these utility classes, per CLAUDE.md's "avoid unnecessary Java-style boilerplate" guidance. Flag this choice to the chapter-converter/reviewer so it's an intentional decision, not an oversight.
* **`TabularMemory` vs. plain dict**: Java wraps a `HashMap<Integer,Double>` in a class mainly to supply a `defaultMemoryValue`. A Python `dict` with `.get(key, default)` covers this in one line; a dedicated `TabularMemory` class is still reasonable to keep the "memory" concept named and testable (used directly in the `TestFunctionFitter.getMemory().size()` assertion), but this is a judgment call for chapter-converter.
* **Interfaces `MemoryFitterI` / `FitterFunctionI`**: Java interfaces exist to allow substitutability; Python's structural typing makes them unnecessary unless a `Protocol` is wanted for documentation/type-checking purposes. Recommend omitting explicit interface classes (per CLAUDE.md) unless the reviewer wants `typing.Protocol` for clarity — low risk either way, chapter has only one concrete implementation of each.
* **Deprecated Java code** (`chapters.ch2.deprecated.*`) does not compile in the Java repo itself and is explicitly called out in `docs/chapter-02.md` as not to be used. Do not translate it. This is a documented inconsistency already flagged in the Java docs themselves, not a new one to report.
* **Plotting infra scope**: `core.plotting_core` / `core.plotting_rl.chart` are large, XChart-specific packages (also used for grid/3D/heatmap plots in later chapters). For ch2, only a small "many lines" + "single XY line" capability is needed. Risk: over-building a large shared Matplotlib plotting core prematurely. Recommend building the minimal `src/core` plotting helpers needed for ch2 now, and letting later chapters extend it — do not attempt to replicate the full `plotting_core`/`plotting_rl` package structure yet.
* **`PathPicsConfig`/`.properties`-based config reading** (`ConfigFactory`, `ConfigReader`, `PropertiesLoader`, `PlotConfig`) is Java-specific plumbing for reading `relexp.properties`. No Python equivalent config file exists in this repo yet. Recommend a simple Python constant or small `pathlib`-based helper (e.g. output dir `run/ch2/output/` or similar) rather than porting a `.properties` reader — flag this as a decision for chapter-converter since it affects where generated PNGs land.
* **`TrainData.create_batch`** (depends on `RandUtil.randomIndices`) is unused by ch2 and should likely be skipped in this pass to keep `TrainData` minimal; confirm no other planned near-term chapter needs it before adding.
* **Randomness in `RunnerSigmoidFunctionFitter`**: unseeded `Math.random()`-equivalent. If a Python smoke test is added for this runner (per `start-runner`), it must not assert exact values — only shape/convergence or that it runs without error, consistent with CLAUDE.md's plot-testing guidance ("verify plot meaning and data, not exact pixels").
