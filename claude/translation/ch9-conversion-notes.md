# Chapter 9 Conversion Notes -- core-converter

Scope: shared/core functionality required by chapter 9 (per
`ch9-analysis.md` sections 4/6/9/10). No `src/chapters/ch9` or `run/ch9`
code was created -- that is `chapter-converter`'s job.

## Files created

* `src/core/gadget/training/weights.py` -- new `Weights` class.
* `src/core/gadget/training/train_data_err.py` -- new `TrainDataErr` thin
  delegating wrapper.
* `src/core/nextlevelrl/__init__.py`, `src/core/nextlevelrl/radial_basis/__init__.py`
  -- new package.
* `src/core/nextlevelrl/radial_basis/kernel.py` -- `Kernel`.
* `src/core/nextlevelrl/radial_basis/kernels.py` -- `Kernels`.
* `src/core/nextlevelrl/radial_basis/activations.py` -- `Activations`.
* `src/core/nextlevelrl/radial_basis/weight_updater.py` -- `WeightUpdater`.
* `src/core/nextlevelrl/radial_basis/td_error_clipper.py` -- `TdErrorClipper`.
* `src/core/nextlevelrl/radial_basis/rbf_network.py` -- `RbfNetwork`.
* `src/core/plotting_rl/error_band_moving_average.py` -- new generic
  moving-average error-band helper (promoted from chapter 8, see below).

## Files edited

* `src/core/gadget/training/train_data.py` -- added `create_batch(k)` and
  `inputs_as_list_list()` to the existing `TrainData`. No existing method
  was changed.
* `src/chapters/ch8/plotting/error_band_plotter_parking.py` -- refactored
  `plot_error_band_parking` to delegate its filtering/plotting to the new
  `core.plotting_rl.error_band_moving_average.plot_error_band_moving_average`
  helper instead of duplicating the moving-average logic locally. Public
  API (`plot_error_band_parking(recorder, measure, n_windows=, ax=)`,
  `plot_train_evolution(trainer, ax=)`), the empty-recorder `ValueError`,
  and all plotted values/labels are unchanged -- verified by re-running
  `tests/chapters/ch8/test_plotting.py` (all pass unmodified).

## Key decision 1: unifying the two Java `Weights` classes

Java has two near-duplicate `Weights` classes:
`core.foundation.gadget.training.Weights` (used by the linear fitter) and
`core.nextlevelrl.radial_basis.Weights` (used by `RbfNetwork`). They
differ only in:

1. `allWithValue`'s fill mechanism -- a literal `double` vs. a
   `DoubleSupplier`.
2. The array getter's copy-vs-alias semantics -- `getArray()` (linear
   fitter's class) returns the live backing array; `getWeights()` (RBF's
   class) returns a defensive copy.

Both classes were unified into one `src/core/gadget/training/weights.py`,
reused by both the (not-yet-translated) linear-fitter code and by
`RbfNetwork`, per the analysis's explicit recommendation:

* `all_with_value(size, value)` accepts either a plain float (fixed fill
  value, matching the linear fitter's usage) or a zero-argument callable
  (per-weight value supplier, matching `RbfNetwork`'s usage and the
  DoubleSupplier variant). Detected via `callable(value)`.
* `get_array()` always returns a defensive copy (the RBF class's
  behavior). This is safe: a full-repo search confirmed `getArray()`
  (the alias-returning variant) is never actually called anywhere in the
  Java source or test trees -- only `getWeights()`/`setWeights()` are
  used externally -- so no caller could have relied on mutating the live
  array through the returned reference.

This is a deliberate deviation from a strict 1:1 file mapping: a reader
comparing this one Python file will need to check BOTH
`core/foundation/gadget/training/Weights.java` and
`core/nextlevelrl/radial_basis/Weights.java` on the Java side. Verified
against both Java sources' `TestWeights` (chapters/ch9) assertions via a
manual smoke check (all-zero, all-with-value, get/set, size) -- all match.

## Key decision 2: `TrainDataErr` as a thin wrapper

Ported as a thin dataclass wrapper around `TrainData`
(`src/core/gadget/training/train_data_err.py`), delegating every method
and renaming `output`/`outputs` to `error`/`errors`, matching the Java
class's own delegation pattern closely. Chosen over "just reuse
`TrainData` and rename at the call site" because `WeightUpdater` and (the
not-yet-translated) `WeightUpdaterLinear` both read `.error(i)`
semantically -- a real (if thin) wrapper keeps that call-site vocabulary
correct without callers having to remember "output actually means error
here".

## Key decision 3: promoting the moving-average error-band plot

Chapter 8's `plot_error_band_parking` (moving average of a trajectory,
plus a second moving-average pass over `abs(filtered - raw)` as the band
half-width) is structurally identical to what chapter 9 needs for its
LOSS/PRED1/PRED10 training-curve plots. Rather than duplicate the
algorithm into a chapter-9-local file, it was promoted into
`src/core/plotting_rl/error_band_moving_average.py` as a generic
`plot_error_band_moving_average(y_data, y_label, x_label=, n_windows=, ax=, color=)`
function operating on a plain `list[float]`, with no chapter-8-specific
types.

Chapter 8's own `error_band_plotter_parking.plot_error_band_parking` was
then refactored to delegate to this shared helper (kept the recorder/
measure-specific empty check and its own `X_LABEL`/label wiring) rather
than being left as an untouched duplicate. This was the "have ch8
delegate" option from the two offered in the task -- chosen over
"leave ch8 untouched and duplicate for ch9" specifically to avoid two
copies of the same filtering algorithm going forward, per CLAUDE.md's
general anti-duplication guidance. `tests/chapters/ch8/test_plotting.py`
passes unmodified after the refactor, confirming no observable behavior
changed.

## Key decision 4: `Accumulator` NOT ported (plain float field instead)

`RbfNetwork.lossCalculator` (Java `Accumulator`: `add`/`value`/`reset`, a
running sum) was implemented as a private `_loss_sum: float` field
directly on `RbfNetwork` (reset in `fit`/`fit_from_errors`, incremented
in the internal `_fit` step, divided by kernel count in `loss()`) rather
than porting a standalone `Accumulator` class. This follows the existing
chapter-8 precedent (`src/chapters/ch8/domain/trainer/training_stats.py`
made the same choice for an identical two-line running-sum pattern) and
CLAUDE.md's general guidance against unnecessary wrapper classes.
`RbfNetwork.loss()` is not called by any of chapter 9's runners/tests, so
this is low-stakes either way, as the analysis noted.

## Key decision 5: `FastExpNegInput` not ported

Per the analysis's explicit recommendation, `Kernel.activation` uses
`math.exp` directly rather than porting the lookup-table `exp`
approximation -- a pure performance optimization in Java with no
behavioral difference worth preserving (the exact function is strictly
more accurate).

## Key decision 6: collapsed `outPut`/`outPutListIn` API duplication

Java's `RbfNetwork` has separate `outPut(double[])` and
`outPutListIn(List<Double>)` methods (and the no-normalize equivalents)
purely because Java distinguishes primitive arrays from boxed lists.
Since Python has no such distinction (`TrainData`/`Kernels` already use
plain `list[float]` throughout), the Python `RbfNetwork` exposes a single
`out_put(input_)` / `out_put_no_normalize(input_)` pair. Whoever writes
`run/ch9/runner_radial_basis_3d_function.py` /
`runner_plot_single_rbf.py` should call `out_put` /
`out_put_no_normalize`, not a `*_list_in` variant (none exists).

## RBF formulas verified against Java source (ch9-analysis.md section 6)

* `gamma = 1 / (2 * sigma^2)`, `activation(x) = exp(-sum_d(gamma_d * (x_d - center_d)^2))`.
* Sum-normalization with the two-branch epsilon guard: `denominator = sum`
  if `sum >= EPS (1e-6)` else `sum + EPS` -- preserved exactly (not a
  naive unconditional `sum + eps`).
* `WeightUpdater`: `gradient[k] = mean_i(error[i] * activation[i][k])`,
  `weights[k] += learning_rate * gradient[k]` -- PLUS sign, matching the
  linear fitter's convention (both are `+= learning_rate * mean(error * phi_or_activation)`).
* `RbfNetwork.fit(data, n_fits)` does NOT mini-batch internally -- every
  inner fit step uses the entire supplied `TrainData` (no `create_batch`
  call anywhere in `RbfNetwork`/`WeightUpdater`), unlike the
  (not-yet-translated) `LinearFitter.fit`, which does sub-batch via
  `TrainData.create_batch`. `_loss_sum` resets once per outer `fit(...)`
  call, not per inner step.
* `TdErrorClipper` uses `error_bound = math.inf` as the substitute for
  Java's `Double.MAX_VALUE` default (`RbfNetwork.of`'s 3-arg overload) --
  functionally identical (no finite error ever exceeds either bound, so
  clipping is a no-op either way), and considered a clearer idiom than
  reproducing a huge finite literal.

All of the above verified numerically via a manual smoke check
reproducing `TestWeights`, `TestKernels.testGetActivationOfSingleInput`,
and `TestRbfNetwork.whenTrained_thenCorrectOutput` (2-kernel, 2-point fit,
1000 fits, learning_rate=0.5) -- outputs converged to 1.0 and 2.0 within
the Java test's 0.01 tolerance (actual: 1.0000001, 1.9999999).

## Existing core functionality confirmed reused, not recreated

* `src/core/util/math_util.py` (`clip`) -- used by `TdErrorClipper`, as-is.
* `src/core/gadget/cond/counter.py` (`Counter`) -- used by
  `TdErrorClipper`'s clip-count tracking, as-is.
* `src/core/gadget/math/moving_average.py` (`MovingAverage`) -- used by
  the newly promoted `error_band_moving_average.py`, as-is.
* `src/core/gadget/training/value_calculator.py` -- already present from
  an earlier chapter; confirmed (per the analysis) that chapter 9 does
  not actually call it despite being listed in the Java docs as a shared
  dependency of the package.

## Not translated (out of core-converter scope for chapter 9)

Per the task boundary, none of the following were created -- they belong
to `chapter-converter`:

* `gradient_descent` package (`LinearFitter`, `PhiExtractor`,
  `WeightUpdaterLinear`, `OutPutCalculator`).
* `factory` package (`TrainDataLinearFitterFactory`, `Radial3dFactory`,
  `DataGeneratorNeuralFactory`, `NeuralNetBuilder`).
* Chapter-9 `plotting` package (`MeasuresOneDimRegressionNeural(Enum)`,
  `NeuralOneDimRegressionRecorder`,
  `ErrorBandPlotterNeuralOneDimRegression` -- this last one should become
  a thin wrapper over `core.plotting_rl.error_band_moving_average`, now
  that it exists).
* The 5 runners under `run/ch9`.
* The Deeplearning4j neural-network translation-strategy decision
  (hand-rolled NumPy net vs. a library dependency) -- flagged by the
  analysis as needing an explicit choice by whoever translates
  `RunnerTrainerNeuralOneDimensional`; still unresolved, not a core
  dependency.

## Unresolved / flagged issues

* **Pre-existing test bug, not mine to fix**:
  `tests/core/gadget/training/test_train_data.py::test_inputs_as_list_list_returns_all_inputs_in_order`
  fails with `TypeError: pytest.approx() does not support nested data
  structures` -- `pytest.approx([[0.1], [0.3], ...])` is called on a
  nested list, which this pytest version rejects outright (not an
  assertion failure). `TrainData.inputs_as_list_list()` itself was
  verified correct by hand (`[[0.1], [0.3], [0.5], [0.8], [1.0]]`,
  matching the test's own `expected`) and by the passing
  `test_inputs_as_list_list_on_empty_data_is_empty` test in the same
  file. This is a test-authoring bug in an already-existing file (from
  `python-test-writer`, not created by this agent) -- left for the
  fixer loop per this agent's mandate not to modify tests. Fix is
  mechanical: compare with plain `==` instead of `pytest.approx`, or
  flatten and compare element-wise.
* `tests/chapters/ch9/*` (already present, written by
  `python-test-writer`) fail to collect with
  `ModuleNotFoundError: No module named 'src.chapters.ch9'` -- expected,
  since chapter-9 code has not been translated yet; will resolve once
  `chapter-converter` runs.
* Full test suite re-run (`pytest tests/ -q --ignore=tests/chapters/ch9`):
  986 passed, 1 pre-existing failure (above), 1 skipped, no regressions
  introduced by this work.

---

# Chapter 9 Conversion Notes -- chapter-converter

Scope: `src/chapters/ch9/` and `run/ch9/` (chapter-local code and
runners). Reused `src/core/` and `src/chapters/ch9`'s already-existing
tests as-is; did not modify either.

## Files created

`src/chapters/ch9/`:

* `gradient_descent/phi_extractor.py` -- `PhiExtractor`.
* `gradient_descent/output_calculator.py` -- `OutputCalculator` (idiomatic
  spelling, per `ch9-test-notes.md`'s flagged naming choice -- the tests
  import `OutputCalculator`, not `OutPutCalculator`).
* `gradient_descent/weight_updater_linear.py` -- `WeightUpdaterLinear`.
* `gradient_descent/linear_fitter.py` -- `LinearFitter`.
* `factory/train_data_linear_fitter_factory.py` -- `get_train_data(min_x, max_x)`.
* `factory/radial_3d_factory.py` -- `create_kernels()`, `create_train_data(fn)`,
  `create_array_data(fn)`, `get_x_data()`, `get_y_data()`.
* `factory/data_generator_neural_factory.py` -- `generate_data(n_samples, lower, upper)`.
* `factory/neural_net_builder.py` -- `SimpleNeuralNet`, `build_will_work()`,
  `build_will_fail()`, `WEIGHT_INIT_WORK`, `WEIGHT_INIT_FAIL`, `LEARNING_RATE`.
* `plotting/measures_one_dim_regression_neural.py` -- `MeasuresOneDimRegressionNeural`.
* `plotting/measures_one_dim_regression_neural_enum.py` -- `MeasuresOneDimRegressionNeuralEnum`.
* `plotting/neural_one_dim_regression_recorder.py` -- `NeuralOneDimRegressionRecorder`.
* `plotting/error_band_plotter_neural_one_dim_regression.py` -- thin
  wrapper over `core.plotting_rl.error_band_moving_average`, mirroring
  chapter 8's `error_band_plotter_parking.py`.

`run/ch9/` (5 runners, all matching the module-path/signature contract
`ch9-test-notes.md` assumed for `test_runner_smoke.py`):

* `runner_linear_fitter.py`
* `runner_plot_single_rbf.py`
* `runner_radial_basis_1d_line_only_mini_batch.py`
* `runner_radial_basis_3d_function.py`
* `runner_trainer_neural_one_dimensional.py`

All `__init__.py` files for the new packages were also added (empty,
matching the codebase's existing convention).

## Test results

`pytest tests/chapters/ch9/ -v`: **95 passed, 1 failed** (see "Unresolved
issues" below). All 4 previously-`ModuleNotFoundError`-collection-erroring
test files now collect and pass; all 17 previously-failing runner-smoke
tests except one now pass.

`pytest tests/ -q --ignore=tests/chapters/ch9`: 994 passed, 1 skipped, no
regressions in any other chapter.

Manual runner sanity checks (`python -c ...` importing `run.ch9.*` and
calling `main()` directly with small workloads, `show=False`):
`runner_linear_fitter.main(n_epochs=30, batch_size=1)` converged from
error 10.5 to 0.85; `runner_radial_basis_1d_line_only_mini_batch.main(n_fits=200)`
ran cleanly. Both matched the pytest smoke-test results.

## Key decisions / Python-specific notes

* **`OutputCalculator` naming**: kept the idiomatic Python spelling
  (matching the pre-existing test file's import), not a literal port of
  Java's `OutPutCalculator`.
* **Java `n_dim` quirk preserved**: `RunnerPlotSingleRbf`/
  `RunnerRadialBasis1dLineOnlyMiniBatch`/`RunnerRadialBasis3dFunction` all
  pass an `n_dim` to `RbfNetwork.of` that is sometimes inconsistent with
  the kernels' actual dimensionality (e.g. `n_dim=2` for the 1D single-RBF
  demo). This is harmless (it only sizes an internal pre-allocation
  overwritten on first fit) and is preserved as in Java rather than
  "corrected", consistent with `test_rbf_network.py`'s own documented
  precedent for the same quirk.
* **Discrepancy found vs. `ch9-analysis.md`**: section 3 of the analysis
  states `RunnerPlotSingleRbf`'s single kernel is "centered at `MAX_X=3.0`
  in every case". Tracing the actual Java source
  (`ArrayCreatorUtil.createArrayFromStartAndEndWithNofItems(0d, MAX_X, nKernels=1)`
  -> `createArrayFromStartAndEnd(length=1, start=0d, end=MAX_X)`) shows
  that when `length == 1` the array returned is `[start]`, i.e. `[0.0]`,
  not `[MAX_X]` -- confirmed directly against
  `ArrayCreatorUtil.java` lines 41-44. The kernel is actually centered at
  **x=0** for all three sigmas, not x=3. The Python port
  (`run/ch9/runner_plot_single_rbf.py`) follows the real Java behavior
  (`centers = [0.0]`), not the analysis document's description, per
  CLAUDE.md's "the Java source code is the authority for actual
  behavior... if documentation and Java code disagree, report the
  inconsistency" -- reported here. This does not affect any test
  assertion (the smoke test only checks line count and the y-axis label),
  only the visual meaning of the plot.
* **`RunnerLinearFitter`'s `ch11()` output-path bug NOT reproduced** (per
  `ch9-analysis.md` sections 2/6/10 and `ch9-test-notes.md`): the Python
  runner has no save-path concept at all -- like every other chapter's
  runners, it returns `Axes` and leaves saving/showing to the caller
  (`show=True` calls `plt.show()`). A comment in
  `run/ch9/runner_linear_fitter.py`'s module docstring notes the
  deviation from the Java bug.
* **Neural network**: implemented `SimpleNeuralNet` exactly per
  `ch9-test-notes.md`'s specified architecture
  (`h=relu(w1*x+b1)`, `output=w2*h`, no output bias) with a hand-rolled
  full-batch Adam optimizer (`beta1=0.9, beta2=0.999, eps=1e-8`, standard
  defaults -- Java's DL4J `Adam(0.01)` also uses these defaults, so no
  deviation there). All 13 `test_neural_net_builder.py` tests pass,
  including the exact (not approximate) dead-ReLU freeze checks at
  `abs=1e-9`/`abs=1e-12` tolerance -- verified analytically before
  implementing: with `build_will_fail()`'s all -0.1 initialization and
  `x >= 0`, the pre-activation is strictly negative even at `x=0`
  (`-0.1*0 - 0.1 = -0.1 < 0`), so the ReLU derivative is exactly 0 for
  every sample, making every gradient (including `w2`'s, since `h=0`)
  exactly 0, so Adam's first moment/second moment estimates never move
  off 0 and no parameter ever changes.
* **`runner_trainer_neural_one_dimensional`'s epoch/iteration mapping**:
  Java's DL4J version sub-batches within each outer iteration via a
  `ListDataSetIterator` (`BATCH_SIZE=10` mini-batches per epoch, reset
  each outer loop). `SimpleNeuralNet.train_step` is full-batch by
  construction (per `ch9-test-notes.md`'s assumed contract), so each
  outer "iteration" in the Python runner is one full-batch Adam step over
  the entire generated data set -- still one full epoch's worth of
  gradient information per iteration, just not sub-batched internally.
  Documented in the runner's module docstring, not silently glossed over.
* **RBF-3D runner performance**: `RunnerRadialBasis3dFunction`'s default
  workload (400 kernels x 2500 grid points x `n_fits`) is pure-Python
  (no NumPy vectorization in the underlying `core.nextlevelrl.radial_basis`
  classes, per `core-converter`'s implementation). The smoke test uses
  `n_fits=5`, which completes in well under a second; the full
  book-scale default (`n_fits=500`) is noticeably slower but was not
  benchmarked here since no test exercises it and CLAUDE.md does not
  require book-scale runner tests to be fast. Not treated as a defect --
  flagged only as a possible future NumPy-vectorization opportunity for
  `RbfNetwork`/`Activations` if this becomes a real usability problem for
  the book-scale default.

## Unresolved issues for the fixer loop

* **`tests/chapters/ch9/test_runner_smoke.py::test_runner_linear_fitter_error_decreases_over_the_small_run`
  FAILS -- genuine test-parameter bug, not a production-code bug.** The
  test calls
  `runner_linear_fitter.main(n_epochs=50, batch_size=20, learning_rate=0.5, show=False)`
  (i.e. `min_x=0.0, max_x=5.0` defaults, full-batch since
  `batch_size == n_samples == 20`) and asserts `errors[-1] < errors[0]`.
  With `learning_rate=0.5` and the fixed 20-point data set's x-range
  `[0, 5]`, deterministic full-batch gradient descent **diverges**
  (verified independently: a from-scratch, dependency-free re-derivation
  of the exact same update rule -- `w[d] += lr * mean(error * phi[d])`
  each epoch -- run outside any of this chapter's production code shows
  the weights growing from `O(10)` to `O(1e28)` within 50 epochs; the
  eigenvalues of the design matrix `X^T X / n` for `phi=[1,x]`,
  `x in [0,5]` are approximately `9.1` and `0.23`, so the gradient-descent
  stability bound is `learning_rate < 2/9.1 ~= 0.22` -- `0.5` is more than
  double that bound). This is a property of the mathematics, not of this
  port: `LinearFitter`/`WeightUpdaterLinear`'s tests (which use
  `learning_rate=0.9` but a much smaller x-range, `[0.1, 1.0]`, where the
  design matrix's eigenvalues are far smaller) all pass, and this port's
  formulas were independently verified against that same reference
  derivation. Per CLAUDE.md/this agent's mandate ("do not weaken
  assertions merely to make code pass... if a test is genuinely wrong,
  leave it failing and document it"), the test was left unmodified and
  failing rather than silently adjusting the runner or loosening the
  assertion. Suggested fix for the fixer loop: change the test's
  parameters to a stable configuration (e.g. `learning_rate<=0.2` at full
  batch on `[0,5]`, or keep `learning_rate=0.5` but use a smaller
  `batch_size` so each epoch's gradient is noisier/smaller-magnitude) --
  this is a test-file change, which this agent's brief does not authorize
  without flagging it here first.
* No other chapter-9 test failures remain. `RbfNetwork.loss()` remains
  unexercised by any chapter-9 code (matches Java, which never calls it
  either -- noted by `core-converter`).
