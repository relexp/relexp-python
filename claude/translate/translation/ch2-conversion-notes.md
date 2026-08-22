# Chapter 2 Conversion Notes

## core-converter section

### Core files translated

* `src/core/gadget/math/bucket_finder.py` -- `BucketFinder` dataclass.
  Java's `BucketFinder.of(Range<Double>, bucketSize)` (Guava `Range`) is
  replaced by two named factory constructors, `BucketFinder.closed(low,
  high, bucket_size)` (`[low, high]`) and `BucketFinder.open_closed(low,
  high, bucket_size)` (`(low, high]`) -- these are exactly the two shapes
  chapter 2 uses (`FitterFunctionFactory` uses `closed`,
  `FitterSingleParameter` uses `open_closed(-inf, inf, 1)`). `get_bucket`
  returns `int | None` (Python analogue of `Optional<Integer>`).
  `getBucketHalfBucketSizeAbove` was **not translated** -- confirmed
  unused by any ch2 file, per ch2-analysis.md section 4.
  * Numerical note: Java computes the index via `(int) ((value -
    lowerEndpoint) / bucketSize)`. For any value actually inside the
    range this truncating cast is equivalent to `floor` (the difference
    is always non-negative), so `math.floor` is used directly.
  * Special case: when the lower endpoint is `-inf` (the
    `FitterSingleParameter` "single infinite bucket" case), Java's `(int)`
    cast of `+Infinity` silently saturates to `Integer.MAX_VALUE`, making
    every finite value map to that one bucket index. Python's
    `math.floor(inf)` raises `OverflowError`, so this trick cannot be
    ported literally. Implemented as a special case: if the lower bound
    is infinite, every in-range value returns bucket `0`. This preserves
    the only behavior chapter 2 relies on -- "all finite values collapse
    into a single bucket" -- not the specific (and Java-cast-artifact)
    index value. Matches `tests/core/gadget/math/test_bucket_finder.py`,
    which asserts the same-bucket property rather than a literal index.

* `src/core/gadget/training/train_data.py` -- `TrainData` dataclass
  wrapping `list[list[float]]` inputs + `list[float]` outputs (Java is a
  record over `List<double[]>` + `List<Double>`). Translated:
  `empty()`, `add_list_in(input, output)`, `n_samples()`,
  `input_as_list(i)`, `output(i)`, plus `is_empty()` (trivial, mirrors
  Java's `isEmpty`). **Not translated**: `create_batch` (depends on
  `RandUtil.randomIndices`, unused by ch2 -- per ch2-analysis.md,
  intentionally deferred until a chapter needs it), `clear`, `add`
  (double[]-based overload, redundant with `add_list_in` in Python),
  `to_string`/`toString`. `empty()` returns fresh lists per call (via
  `cls(inputs=[], outputs=[])`), not a shared mutable default -- verified
  by `test_two_empty_instances_do_not_share_state`.
  * Index validation: Java's `Preconditions.checkArgument` ->
    `IndexError` (idiomatic Python for out-of-bounds access) rather than
    `ValueError`. Not currently exercised by any test; flagging in case
    the fixer/chapter-converter loop expects a specific exception type.

* `src/core/util/math_util.py` -- `sigmoid(x)` and `clip(value, min_value,
  max_value)`. Java splits these across `SigmoidFunctionsUtil` (a
  `DoubleUnaryOperator` field) and `MathUtil` (a large grab-bag of static
  helpers); only the two functions chapter 2 actually uses are
  translated into one small module, per CLAUDE.md's "avoid unnecessary
  Java-style boilerplate" and ch2-analysis.md section 4. **Not
  translated**: `derSigmoid`, the int-`clip` overload, and all of
  `MathUtil`'s other unrelated helpers (`isZero`, `normalize`,
  `accumulatedSum`, etc.) -- none used by ch2.

### Existing core functionality reused

None -- this is the first core translation pass for this repo (`src/core`
package skeleton with empty `__init__.py` stubs already existed from the
test-writer step; no implementation code existed yet).

### Python-specific decisions

* Used `dataclasses` for `BucketFinder` (frozen, immutable value object --
  matches Java's effectively-immutable `@AllArgsConstructor`-built
  instance) and `TrainData` (mutable, since `add_list_in` mutates
  in-place, matching Java's mutable `ArrayList`-backed record).
* Did **not** translate `core.foundation.util.collections.ListCreatorUtil`,
  `core.foundation.util.rand.RandUtil`, or
  `core.foundation.util.cond.ConditionalsUtil` in this pass -- per
  ch2-analysis.md section 4/10, these are Java-ceremony utilities the
  chapter-converter should replace inline with idiomatic Python
  (`numpy.linspace`/`numpy.arange`, `random.uniform`, plain `if/else`)
  rather than 1:1-ported core modules. If chapter-converter finds it
  needs a shared, reusable version of any of these (not just inline
  one-off usage), that should be raised back to this step or handled as
  a follow-up core addition -- flagging here so it's a visible decision,
  not an oversight.
* Did not translate Guava `Range` as a general-purpose type; `BucketFinder`
  only exposes the two closed-interval shapes chapter 2 needs as named
  constructors instead.

### Unresolved dependencies / open items for chapter-converter

* None blocking. All core dependencies listed in ch2-analysis.md section 4
  that were in scope for this step (`BucketFinder`, `TrainData`, `sigmoid`,
  `MathUtil.clip`) are translated and covered by passing tests.
* Reminder (not this step's job, but noted for chapter-converter): x-value
  list generation (`ListCreatorUtil.createFromStartToEndWithNofItems` for
  `FittingParameters.getXList`, `createFromStartWithStepWithNofItems` for
  the many-lines chart x-axis) and `RandUtil.doubleInInterval` should be
  implemented inline in chapter code (`numpy.linspace(...).tolist()`,
  `random.uniform(...)`, `range(...)`) per ch2-analysis.md's
  recommendation, not as new core modules, unless chapter-converter's own
  judgment differs.

### Test results

`python -m pytest tests/core/ -v` -- **19 passed, 0 failed**
(`tests/core/gadget/math/test_bucket_finder.py`,
`tests/core/gadget/training/test_train_data.py`,
`tests/core/util/test_math_util.py`). No test modifications were made.

## chapter-converter section

### Chapter files translated

* `src/chapters/ch2/domain/fitting/fitting_parameters.py` -- `FittingParameters`
  frozen dataclass (`learning_rate`, `nof_iterations`, `default_memory_value`,
  `range`, `delta_x`, `margin`) with `get_x_list(n_points)`. Java's
  Lombok `@With` per-field `withX` generation is replaced by
  `dataclasses.replace` (no bespoke `with_*` methods), as anticipated by
  `tests/chapters/ch2/test_fitting_parameters.py`. `get_x_list` delegates
  straight to `numpy.linspace(-range, range+margin, n_points)`, which
  already reproduces `ListCreatorUtil.createFromStartToEndWithNofItems`'s
  edge cases (`n_points==0 -> []`, `n_points==1 -> [start]`) natively, so
  no manual special-casing was needed.
* `src/chapters/ch2/domain/fitting/tabular_memory.py` -- `TabularMemory`,
  a thin class wrapping a private `dict[int, float]` with `.of(parameters)`,
  `read`/`write`/`size`; unseen buckets return `parameters.default_memory_value`.
* `src/chapters/ch2/domain/fitting/memory_fitter.py` -- `MemoryFitterOutput`,
  the delta-rule fitter (`.of(bucket_finder, parameters)`, `.fit(data)`,
  `.read(in_)`, `.memory`/`.parameters` attributes). Preserves the exact
  update order (`error = out - memory.read(bucket)` computed against the
  *old* value before writing) and the asymmetric out-of-range handling:
  `fit` silently skips samples with no bucket (Java logs via
  `java.util.logging` and continues -- translated as a bare skip, no
  exception), `read` raises `ValueError` (Java: `Preconditions.checkArgument`).
  `ConditionalsUtil.executeOneOfTwo` was inlined as a plain `if/else`
  per CLAUDE.md and the core-converter's precedent.
* `src/chapters/ch2/domain/parameter_fitting/learning_rate_fitting_results.py`
  -- `LearningRateFittingResults`, thin wrapper over `dict[float, list[float]]`
  with `.empty()`, `.add(lr, outputs)`, `.get_outputs(lr) -> list[float] | None`
  (`None` on miss, mirroring `Map.get`, not an exception).
* `src/chapters/ch2/impl/parameter_fitting/fitter_single_parameter.py` --
  `FitterSingleParameter.of(parameters)` builds a `MemoryFitterOutput` over
  `BucketFinder.open_closed(-inf, inf, 1.0)` -- literally a special case of
  the bucketed fitter, not a separate scalar-fit implementation, matching
  Java's `FitterSingleParameter`/`MemoryFitterOutput` relationship.
* `src/chapters/ch2/impl/function_fitting/fitter_function_output.py` --
  `FitterFunctionOutput` wraps a `MemoryFitterOutput`; `FitterOutCalculator`
  was folded in as a private `read_list` helper (5-line collaborator with a
  single caller, per CLAUDE.md's boilerplate guidance) rather than kept as
  a separate class/file. `read(x)` delegates straight through (can raise);
  `read_list(xs)` clips each `x` into `[-range, range - margin]` (margin
  subtracted from the *upper* bound only) before reading, so it never raises.
* `src/chapters/ch2/factory/fitting_parameters_factory.py` -- `produce_default()`
  (lr=0.1, nof_iterations=100, default_memory_value=0.0, range=10.0,
  delta_x=1.0, margin=0.2).
* `src/chapters/ch2/factory/fitter_function_factory.py` -- `produce_output(parameters)`
  builds a `MemoryFitterOutput` over `BucketFinder.closed(-range, range, delta_x)`
  and wraps it in `FitterFunctionOutput`.
* `src/chapters/ch2/factory/training_results_generator.py` -- `OUTPUT_TARGET`
  (1.0), `START_W` (0.0), `get_training_results(par0, learning_rates)`. For
  each learning rate, builds a fresh `FitterSingleParameter` via
  `dataclasses.replace(par0, learning_rate=lr)`, trains a fresh `TrainData`
  with one sample `([0.0], OUTPUT_TARGET)` for `par0.nof_iterations`
  iterations recording `fitter.read(0.0)` after each, then prepends
  `START_W` (series length = `nof_iterations + 1`).
* `ManyLinesChartCreatorFactory` (Java) had no ch2-specific logic beyond
  axis labels/tick spacing, which are now inline literals in
  `single_parameter_fitting_plotter.py` -- no separate factory file was
  created for it, per ch2-analysis.md section 5's suggestion.
* `MemoryFitterI` / `FitterFunctionI` Java interfaces were **not** translated
  as `typing.Protocol`s -- each has exactly one concrete implementation in
  this chapter and Python's structural typing makes them unnecessary, per
  CLAUDE.md's "avoid unnecessary interfaces" and ch2-analysis.md section 10.

### Runners translated

* `run/ch2/runner_fitter_single_parameter.py` -- `main(learning_rates=[0.1,
  0.2, 0.4, 0.8], nof_iterations=51, show=True)`. Builds params via
  `dataclasses.replace(produce_default(), nof_iterations=...)`, generates
  training results, plots via `plot_single_parameter_fitting`, calls
  `plt.show()` only if `show`. PNG-saving (Java's `ChartSaver`/
  `PathPicsConfig`-based `.properties` path plumbing) was **not** ported --
  see "Python-specific decisions" below.
* `run/ch2/runner_sigmoid_function_fitter.py` -- `main(n_epochs=1000,
  n_points=1000, n_samples=1000, show=True)`. Samples `n_samples` random
  `(x, sigmoid(x))` pairs with `random.uniform(-range, range)` (unseeded,
  matching Java's unseeded `Math.random()`-based `RandUtil.doubleInInterval`),
  trains a `FitterFunctionOutput` for `n_epochs` full passes (`fitter.fit(data)`
  once per epoch, matching Java's `IntStream.range(0, N_EPOCHS).forEach(i ->
  fitter.fit(data))`), then reads back over `parameters.get_x_list(n_points)`
  via `read_list` and plots.
* `run/ch2/runner_plot_sigma.py` -- `main(n_points=1000, show=True)`. Pure
  reference plot of `sigmoid(x)` over `parameters.get_x_list(n_points)`, no
  fitting/memory involved.
* All three expose `main(**overrides, show: bool = True)` as specified by
  `tests/chapters/ch2/test_runner_smoke.py`, with defaults matching the
  Java runners' hard-coded book-scale constants exactly (51 iterations /
  4 learning rates; 1000 epochs / 1000 points / 1000 samples; 1000 points).

### Plotting translated

* `src/chapters/ch2/plotting/single_parameter_fitting_plotter.py` --
  `plot_single_parameter_fitting(results, learning_rates, ax=None) -> Axes`.
  One `ax.plot` call per learning rate (x = iteration index, y = fitted
  value), legend label = `str(learning_rate)`, xlabel "Iteration", ylabel
  "w" -- replaces Java's XChart `ManyLinesChartCreator`/`SwingWrapper`
  chart-building and PNG-saving.
* `src/chapters/ch2/plotting/sigmoid_fitting_plotter.py` -- new module
  (no direct 1:1 Java class; Java built this chart inline in
  `RunnerSigmoidFunctionFitter`/`RunnerPlotSigma` via generic
  `ChartFactory`/`ChartCreatorFactory` XChart helpers).
  `plot_xy_line(x_list, y_list, ax=None, xlabel="x", ylabel="y", label=None)
  -> Axes`, reused for both the true sigmoid and the fitted/tabular
  approximation so both can be overlaid on one shared `Axes` for
  educational comparison, as required by
  `tests/chapters/ch2/test_plotting.py::test_xy_line_plot_can_overlay_a_second_series_on_the_same_axes`.
* Both plotting functions accept an optional `ax` and return the `Axes`
  they drew on (create a new `Figure`/`Axes` via `plt.subplots()` only if
  none is supplied), per CLAUDE.md's "prefer plotting functions that return
  figure or axes objects".

### Python-specific decisions

* **No PNG-saving / `.properties`-config path plumbing was ported.** Java's
  `SingleParameterFittingPlotter.saveAndPlot` (`ChartSaver.saveXYChart` +
  `SwingWrapper.displayChart`) and the runners' `ChartSaver.saveAndShowXYChart`
  calls depend on `PathPicsConfig`/`ConfigFactory`'s `.properties`-file
  reading, which ch2-analysis.md section 10 flagged as out of scope for a
  literal port. The Python runners currently only call `plt.show()` (when
  `show=True`) and return the `Axes`; they do not write a PNG to disk. This
  preserves the *plot itself* faithfully but drops the Java "always saves a
  file under `pathpic.ch2`" side effect. Flagging as a decision point for
  `python-reviewer`: if on-disk PNG output is considered part of "observable
  runner behavior" worth preserving, a small `fig.savefig(...)` call under
  a `run/ch2/output/` (or similar) directory could be added later -- not
  added here to avoid inventing a config-path convention CLAUDE.md didn't
  specify and no test currently requires.
* `TabularMemory` and `LearningRateFittingResults` were kept as small
  dedicated classes rather than bare dicts, per ch2-analysis.md section 10's
  judgment call -- both are directly exercised by name in tests
  (`memory.size()`, `results.get_outputs(lr)`) and carry chapter-specific
  meaning.
* `FitterOutCalculator` (Java) was folded into `FitterFunctionOutput.read_list`
  as a private method rather than kept as a separate class -- it has exactly
  one caller and is five lines in Java.

### Unresolved problems

* **`tests/chapters/ch2/test_function_fitter.py::test_read_list_preserves_order_and_length`
  FAILS** (1 of 46 ch2 tests). Root cause is not a translation bug: it's an
  inherent edge-case consequence of the algorithm's own asymmetry, faithfully
  reproduced from Java. The test trains a sample at exactly `x = range =
  10.0` (bucket index 20, since `BucketFinder.closed(-10, 10, 1)` treats
  `10.0` as its own edge bucket distinct from `[9, 10)`'s bucket 19), then
  reads it back via `read_list([..., 10.0])`, which clips `10.0` down to
  `range - margin = 9.8` before reading (per `FitterOutCalculator`/Java's
  exact `MathUtil.clip(x, -range, range - margin)` -- verified against
  `C:\JavaCode\relexp-java\src\main\java\core\foundation\util\math\MathUtil.java`
  line 25-28, ported verbatim in `src/core/util/math_util.py::clip`). The
  clip lands `9.8` in bucket 19, which was never trained (default value
  `0.0`), so `read_list([10.0])` returns `0.0` instead of the trained `1.0`
  at bucket 20 -- a real consequence of `margin < delta_x` combined with
  training exactly on the range boundary, not a Python-specific defect. The
  same divergence would occur in the Java implementation if driven with
  these exact inputs; no Java test exercises this specific edge case
  (`TestFunctionFitter.java` only calls the unclipped single-value `read`,
  which does not hit this issue -- see the neighboring passing test
  `test_when_fitted_then_correct`). This test was not part of the two
  original Java tests translated near-verbatim; it appears to be a new test
  added by `python-test-writer` whose expectation
  (`ys == pytest.approx([0.0, 0.5, 1.0])`) does not account for the
  margin-vs-delta_x boundary interaction. Per this agent's instructions,
  the test was **not modified**; flagging for `python-fixer`/`python-reviewer`
  to decide whether the test's expectation should be corrected (most likely
  fix) or whether chapter code should change (not recommended -- it would
  mean deviating from Java's clip formula). All other 45 ch2 tests pass;
  full repo suite (`tests/`) is 64 passed, 1 failed with no other
  regressions.
* No other unresolved core-dependency gaps -- all core functionality needed
  (`BucketFinder`, `TrainData`, `sigmoid`, `clip`) was already available
  from the core-converter step and required no changes.
