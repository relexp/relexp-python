# Chapter 9 Test Notes -- python-test-writer

Scope: Python tests specifying chapter 9's behavior, written per
`ch9-analysis.md`. No production Python code was created or modified.
Java was not touched.

## Important context discovered while writing these tests

While inspecting the repository, `src/core/nextlevelrl/radial_basis/`
(`kernel.py`, `kernels.py`, `activations.py`, `weight_updater.py`,
`td_error_clipper.py`, `rbf_network.py`), `src/core/gadget/training/weights.py`,
`src/core/gadget/training/train_data_err.py`, the `create_batch`/
`inputs_as_list_list` extension to `src/core/gadget/training/train_data.py`,
and `src/core/plotting_rl/error_band_moving_average.py` were found
**already implemented**, with a companion `claude/translation/ch9-conversion-notes.md`
written by `core-converter`. That agent's own notes reference test files
under `tests/chapters/ch9/` "already present, written by
python-test-writer" -- i.e. a prior pass of this same role apparently
ran before this one (this agent has no memory of that run; the working
tree shows no committed trace of it, only core-converter's resulting
production code and notes). Practical effect: rather than writing
purely speculative tests for the already-implemented core modules, the
tests below for `Weights`, `TrainData` (extension), `TrainDataErr`,
`Kernel`, `Kernels`, `Activations`, and `RbfNetwork` were **verified to
actually pass against the real implementation** (see "Verification"
below). Everything under `src/chapters/ch9/` and `run/ch9/` still does
**not** exist -- that remains `chapter-converter`'s job, and those
tests are pure specifications, exactly as instructed.

## Verification performed

```
pytest tests/core/gadget/training/test_weights.py \
       tests/core/gadget/training/test_train_data.py \
       tests/core/gadget/training/test_train_data_err.py \
       tests/chapters/ch9/test_kernels.py \
       tests/chapters/ch9/test_activations.py \
       tests/chapters/ch9/test_rbf_network.py
```
-> all pass (47 tests) against the real `core-converter` implementation.

```
pytest tests/chapters/ch9 tests/core/gadget/training --continue-on-collection-errors
```
-> 55 passed (the already-implemented core pieces above), 17 failed
(the 5-runner `test_runner_smoke.py`, failing at test-body `importlib`
time with `ModuleNotFoundError: No module named 'run.ch9'` -- expected),
9 collection errors (the gradient_descent/factory/plotting chapter-9
test files, failing with `ModuleNotFoundError: No module named
'src.chapters.ch9'` -- expected, since `chapter-converter` has not run).
This is the intended state per this agent's brief: tests act as
specifications and fail on import until production code exists.

One pre-existing nested-`pytest.approx()` bug (`pytest.approx()` on a
`list[list[float]]` raises `TypeError` in the installed pytest version,
rather than comparing) was hit twice while writing new tests --
`test_train_data.py::test_inputs_as_list_list_returns_all_inputs_in_order`
(flagged by `core-converter`'s own notes as a "pre-existing" bug it
found but was not its job to fix) and a self-inflicted instance in the
new `test_train_data_err.py`. Both were fixed here (compare row-by-row
with `pytest.approx` per row, instead of wrapping the whole nested list)
-- this is a test-authoring fix, not a change to assertion strength.

## Java tests translated

All 8 Java test files under `C:\JavaCode\relexp-java\src\test\java\chapters\ch9`
(confirmed: no chapter-9 Java tests live anywhere under `src/test/java/core`,
despite `Kernel`/`Kernels`/`Activations`/`RbfNetwork`/`Weights` being CORE
classes -- their only Java tests are the `chapters/ch9` ones below, so
the Python translations stay co-located in `tests/chapters/ch9/` too,
per `ch9-analysis.md` section 9's suggested file list):

| Java test | Python test | Notes |
|---|---|---|
| `TestPhiExtractor.java` | `tests/chapters/ch9/test_phi_extractor.py` | All 4 Java cases translated (`of`, `nPhis`, `getPhi` via list-ctor, `getPhi` via `empty()+addFunction`), plus 2 additional tests (empty-extractor state isolation, out-of-range index). |
| `TestOutPutCalculator.java` | `tests/chapters/ch9/test_output_calculator.py` | All 4 Java cases translated verbatim (construction, dot-product output, zero weights, bias+identity on 1-element input). |
| `TestWeights.java` | `tests/core/gadget/training/test_weights.py` | All 4 Java cases translated, plus `of(list)` (needed by `TestOutPutCalculator`), `set_weights` bulk update + mismatch-length rejection, and a state-isolation guard. **Verified passing against the real implementation.** |
| `TestWeightUpdaterLinear.java` | `tests/chapters/ch9/test_weight_updater_linear.py` | The 100-iteration convergence case translated verbatim, plus a single-step "error decreases" check and a weights/nPhis length-mismatch rejection check. |
| `TestLinearFitter.java` | `tests/chapters/ch9/test_linear_fitter.py` | All 4 Java cases translated (single-sample fit, full-batch fit, `calc_out`, `calc_outputs`), plus 4 additional tests for `fit_and_return_error_per_epoch`'s documented "reference captured once, evaluated BEFORE the epoch's update" ordering (`ch9-analysis.md` section 10's specifically flagged risk) and `fit`'s validation (`n_epochs>0`, `batch_size<=n_samples`). |
| `TestKernels.java` | `tests/chapters/ch9/test_kernels.py` | All 5 Java cases translated (identity-based `is`, not value equality, matching Java's reference-equality assertions), plus formula-level checks (gamma/sigma relationship, activation-at-center, sum-normalization, and the two-branch EPS guard from `ch9-analysis.md` section 6). **Verified passing.** |
| `TestActivations.java` | `tests/chapters/ch9/test_activations.py` | All 4 Java cases translated, including the literal `N_DIM==nSamples()` coincidence in `testChangeActivations` (documented as a preserved Java quirk, not "fixed"), plus a per-kernel-length shape check and a `get(sample,kernel)` vs. whole-row cross-check. **Verified passing** (adjusted to the real `TrainDataErr`-based `calculate_activations` signature and the real `get_sample`/`get(i,k)` method names -- see "Alignment adjustments" below). |
| `TestRbfNetwork.java` | `tests/chapters/ch9/test_rbf_network.py` | The 1000-fit, 2-kernel/2-point convergence case translated verbatim with the same 0.01 tolerance, plus zero-init/zero-output-before-fitting checks and a data-correspondence check for `out_put`/`out_put_no_normalize` against independently-computed normalized/raw kernel activations. **Verified passing** (adjusted to the real `out_put` method name -- see below). |

## Alignment adjustments made after discovering the existing core implementation

* `RbfNetwork`'s forward-pass method is `out_put(input_)` /
  `out_put_no_normalize(input_)`, not `output(...)` -- Python
  snake_case of Java's `outPut`/`outPutNoNormalizeListIn`, collapsing
  the array-vs-list Java overload split (core-converter's "Key decision
  6"). All RbfNetwork tests use `out_put`.
* `Activations.calculate_activations(data, kernels)` requires a
  `TrainDataErr`-shaped object (it calls `data.inputs()` as a method),
  not a raw `TrainData` -- `test_activations.py` wraps sample data with
  `TrainDataErr.of(inputs, errors)`.
* `Activations`'s whole-row accessor is `get_sample(idx_sample)`
  (Python can't overload by arity like Java's `get(int)` vs.
  `get(int,int)`); the two-arg scalar accessor is `get(idx_sample,
  idx_kernel)`.

## Additional tests added (beyond literal Java translation)

* **`tests/core/gadget/training/test_train_data.py`** (extended, no
  existing test modified/removed): `create_batch(k)` -- returns the
  requested count, samples the full data set without duplication when
  `k==n_samples`, samples without replacement over 20 repeated draws,
  preserves input/output pairing, does not mutate the source;
  `inputs_as_list_list()` -- order-preserving, empty-safe.
* **`tests/core/gadget/training/test_train_data_err.py`** (new): direct
  coverage for a core class core-converter implemented but that had no
  dedicated test yet (only indirect exercise via `test_activations.py`).
* **`tests/chapters/ch9/test_train_data_linear_fitter_factory.py`** (new):
  no Java test exists for `TrainDataLinearFitterFactory`; added because
  a translation slip in its hand-typed 20-value series or x-spacing
  would silently distort `RunnerLinearFitter`'s plotted output.
* **`tests/chapters/ch9/test_radial_3d_factory.py`** (new): no Java test
  exists for `Radial3dFactory`; added to pin down the 400-kernel
  (20x20) grid shape and the `sigma = K_SIGMA * (range/(nKernels-1))`
  formula per axis (`ch9-analysis.md` section 2), since
  `RunnerRadialBasis3dFunction`'s heat-map comparison depends on it.
* **`tests/chapters/ch9/test_data_generator_neural_factory.py`** (new):
  no Java test exists; trivial `y=x` identity-data coverage.
* **`tests/chapters/ch9/test_neural_net_builder.py`** (new, no Java
  test exists -- see "The hand-rolled neural network" below).
* **`tests/chapters/ch9/test_neural_one_dim_regression_recorder.py`**
  (new): no Java test exists for `MeasuresOneDimRegressionNeural(Enum)`/
  `NeuralOneDimRegressionRecorder`; added following the established
  ch8 pattern (`test_training_stats.py`/`test_recorder_trainer_parking.py`)
  since these are simple, cheap-to-test data classes feeding the
  runner's plots.
* **`tests/chapters/ch9/test_runner_smoke.py`** (new): smoke coverage
  for all 5 runners (see "Runner coverage" below).

## The hand-rolled neural network (`NeuralNetBuilder` replacement)

Per the coordinator's decision (not re-litigated) and this agent's
brief: `chapters.ch9.factory.NeuralNetBuilder`'s Deeplearning4j network
is specified as a small hand-rolled NumPy network in
`src/chapters/ch9/factory/neural_net_builder.py` (module path assumed
per `ch9-analysis.md` section 9's "Suggested Python files").

**Architecture assumed (this agent's design choice, documented in
`test_neural_net_builder.py`'s module docstring in full, summarized
here):**

```
h      = relu(w1 * x + b1)   # dense layer: weight AND bias
output = w2 * h                # output layer: weight ONLY, no bias
```

This **deliberately omits the output-layer bias** that Java's DL4J
`OutputLayer` would have by default. Reasoning: with an output bias
present, even a fully "dead" ReLU unit (`h==0` for every sample) leaves
that bias as a free, non-gated parameter whose gradient
(`d(loss)/d(bias) = -2*mean(residual)`) is generally nonzero -- it would
drift toward fitting the data's mean, so the network's loss and
predictions would NOT stay exactly flat, contradicting
`ch9-analysis.md` section 6's documented claim ("loss stays flat,
predictions never move off their initial value"). Omitting the output
bias makes every trainable parameter's gradient **exactly** zero when
the hidden ReLU unit is dead (provable, not just empirically observed),
which is what the user's brief explicitly asked these tests to verify.
This is flagged as a deliberate, documented deviation from a literal
DL4J-shape port, not a silent simplification.

With this architecture and training inputs `x in [0, 10]`
(`DataGeneratorNeuralFactory`'s domain):
* `build_will_fail()` (all params = -0.1): pre-activation
  `-0.1*x - 0.1 <= -0.1 < 0` for every `x >= 0` -> `h` is exactly 0 for
  every sample from the first forward pass -> output is exactly 0
  everywhere -> every gradient is exactly 0 -> loss/predictions/weights
  are all bit-exact-frozen for any number of training iterations.
  Verified with `abs=1e-9`/`abs=1e-12` tolerances (not a loose
  "roughly the same" check).
* `build_will_work()` (all params = +0.1): pre-activation
  `0.1*x + 0.1 >= 0.1 > 0` for every `x >= 0` -> the ReLU unit is always
  in its linear regime -> the network has full 2-degree-of-freedom
  expressiveness (slope=`w2*w1`, intercept=`w2*b1`) to fit `y=x`, and is
  tested to actually do so (loss drops below 5% of its initial value
  and below an absolute 0.5; predictions at x=1/x=10 land within 0.5 of
  1.0/10.0) after 4000 full-batch Adam steps at the Java-documented
  `learning_rate=0.01`.

**Assumed module contents** (full detail in the test file's docstring):
`SimpleNeuralNet` class with `w1`/`b1`/`w2`/`learning_rate` attributes
and `forward(x)`, `predict(xs)`, `loss(xs, ys)` (side-effect-free MSE),
`train_step(xs, ys)` (one full-batch Adam update) methods; module-level
`WEIGHT_INIT_WORK=0.1`, `WEIGHT_INIT_FAIL=-0.1`, `LEARNING_RATE=0.01`
constants; `build_will_work()`/`build_will_fail()` factory functions.

## Runner coverage

`tests/chapters/ch9/test_runner_smoke.py` covers all 5 Java runners
under `C:\JavaCode\relexp-java\src\run\java\ch9`. Since chapter 9 has no
Java-side lightweight-parameters factory for any runner (unlike some
earlier chapters) and no Java runner-scale regression test exists at
all (`ch9-analysis.md` section 7), every assumed `run/ch9/*.py`
`main()` follows the ch8 precedent
(`run/ch8/runner_trainer_parking.py`'s overridable `max_steps`) of
accepting small-workload keyword overrides plus `show: bool`:

* `run/ch9/runner_linear_fitter.py`:
  `main(n_epochs=100, batch_size=1, min_x=0.0, max_x=5.0, learning_rate=0.1, show=True) -> (fitter, data, errors, axes)`,
  `axes=[scatter_and_line_ax, error_chart_ax]`. Tested with `n_epochs=20`/`50`.
  Note: the Python runner should NOT reproduce Java's `ch11()`
  output-path bug (`ch9-analysis.md` sections 2/6/10) -- no test here
  depends on a save path since Python plotting returns `Axes` rather
  than saving by default.
* `run/ch9/runner_plot_single_rbf.py`: `main(show=True) -> ax` (single
  chart, 3 sigma lines; no training, so no workload override needed).
* `run/ch9/runner_radial_basis_1d_line_only_mini_batch.py`:
  `main(n_fits=1000, show=True) -> (rbf_network, axes)`,
  `axes=[correlation_ax, kernel_weight_ax]`. Tested with `n_fits=50`.
* `run/ch9/runner_radial_basis_3d_function.py`:
  `main(n_fits=500, show=True) -> (rbfn, axes)`,
  `axes=[reference_heatmap_ax, rbf_heatmap_ax]`. Tested with `n_fits=5`
  (400 kernels x 2500 grid cells is still fast at 5 fits).
* `run/ch9/runner_trainer_neural_one_dimensional.py`:
  `main(n_iter=100, n_samples=100, use_working_init=True, show=True) -> (net, recorder, axes)`,
  `axes` has 4 entries (1 correlation chart + LOSS/PRED1/PRED10 error
  bands, per `ch9-analysis.md` section 8). `use_working_init` is a
  **Python-only addition** (Java hard-codes `buildWillWork()` and only
  *documents*, via a code comment, that a reader can manually swap in
  `buildWillFail()` -- section 3) so `test_runner_trainer_neural_failing_init_keeps_loss_trajectory_flat`
  can exercise the dead-ReLU demo end-to-end at the runner level without
  editing production code, consistent with ch8's precedent of adding
  test-only override parameters.

If `chapter-converter` finds any of these workload sizes hard-coded and
impractical to override without changing runner semantics, that should
be documented rather than silently worked around (per this agent's
"do not alter production code" mandate and CLAUDE.md).

## Plotting coverage

* Chapter-9's RBF/linear-fitter runners build charts inline (no
  chapter-9 `plotting` classes involved, per `ch9-analysis.md` section
  2) -- covered entirely through `test_runner_smoke.py`'s axis/label/
  line-count assertions (scatter+line, error curve, single-RBF 3-sigma
  curve, RBF-1D correlation+kernel-weight charts, RBF-3D dual heat
  maps).
* The neural-network demo's `plotting` package
  (`MeasuresOneDimRegressionNeural(Enum)`, `NeuralOneDimRegressionRecorder`)
  has direct unit coverage in `test_neural_one_dim_regression_recorder.py`.
  `ErrorBandPlotterNeuralOneDimRegression` itself has no dedicated unit
  test (matching the Java source, which has none either) -- it is
  assumed to become a thin wrapper over the **already-implemented**
  `src/core/plotting_rl/error_band_moving_average.plot_error_band_moving_average`
  (confirmed present and working, per `ch9-conversion-notes.md` "Key
  decision 3" -- chapter 8's equivalent plotter already delegates to it),
  and its LOSS/PRED1/PRED10-axis-count behavior is covered indirectly
  through `test_runner_smoke.py`'s `axes` length/flat-trajectory checks.
* All plot tests use `matplotlib.use("Agg")` and assert on meaningful
  properties (axis labels, line/series counts, data correspondence),
  never pixels, per CLAUDE.md/this agent's spec.

## Core coverage

* `tests/core/gadget/training/test_weights.py` (new) -- **verified
  passing** against the real unified `Weights` class.
* `tests/core/gadget/training/test_train_data.py` (extended) --
  `create_batch`/`inputs_as_list_list` additions **verified passing**.
* `tests/core/gadget/training/test_train_data_err.py` (new) --
  **verified passing**.
* `tests/chapters/ch9/test_kernels.py`, `test_activations.py`,
  `test_rbf_network.py` (new, but production classes are CORE) --
  **verified passing**. Kept under `tests/chapters/ch9/` rather than a
  `tests/core/nextlevelrl/` tree, matching where their only Java tests
  live (`ch9-analysis.md` section 9's suggested file list) -- flagged
  as a deliberate test-location choice, not an oversight, in case a
  reviewer expects core-class tests strictly under `tests/core/`.

## Unresolved ambiguities / assumed module paths for chapter-converter

Everything below is **not yet implemented**; module paths are this
agent's best-guess specification, to be aligned by `chapter-converter`:

* `src/chapters/ch9/gradient_descent/phi_extractor.py` -- class `PhiExtractor`.
* `src/chapters/ch9/gradient_descent/output_calculator.py` -- class
  `OutputCalculator` (idiomatic spelling of Java's `OutPutCalculator`;
  flagged in `test_output_calculator.py`'s docstring as a naming choice
  that can be reverted to a literal `OutPutCalculator` spelling with no
  behavioral impact if the converter prefers 1:1 Java-name comparability).
* `src/chapters/ch9/gradient_descent/weight_updater_linear.py` -- class
  `WeightUpdaterLinear`, `update_weights(data: TrainData, weights: Weights)`.
* `src/chapters/ch9/gradient_descent/linear_fitter.py` -- class
  `LinearFitter` exposing `.weights`/`.data` as plain attributes
  (idiomatic replacement for Java's Lombok `@Getter`), `fit(n_epochs,
  batch_size)`, `fit_and_return_error_per_epoch(n_epochs, batch_size)`,
  `calc_out(input)`, `calc_outputs(inputs)`.
* `src/chapters/ch9/factory/train_data_linear_fitter_factory.py` --
  function `get_train_data(min_x, max_x) -> TrainData`.
* `src/chapters/ch9/factory/radial_3d_factory.py` -- functions
  `create_kernels()`, `create_train_data(fn)`, `create_array_data(fn)`,
  `get_x_data()`, `get_y_data()`.
* `src/chapters/ch9/factory/data_generator_neural_factory.py` --
  function `generate_data(n_samples, lower, upper) -> tuple[list[float], list[float]]`.
* `src/chapters/ch9/factory/neural_net_builder.py` -- see "The
  hand-rolled neural network" above for the full assumed contract.
* `src/chapters/ch9/plotting/measures_one_dim_regression_neural.py` --
  dataclass `MeasuresOneDimRegressionNeural(error, value_left, value_right)`.
* `src/chapters/ch9/plotting/measures_one_dim_regression_neural_enum.py`
  -- `MeasuresOneDimRegressionNeuralEnum` (LOSS/PRED1/PRED10), following
  the established `description`+`map_function` idiom from
  `src/chapters/ch8/plotting/measures_parking_training_enum.py`.
* `src/chapters/ch9/plotting/neural_one_dim_regression_recorder.py` --
  `NeuralOneDimRegressionRecorder` with `empty()`, `add(measures)`,
  `trajectory(measure)`, `measures_list`, following
  `src/chapters/ch8/plotting/recorder_trainer_parking.py`'s pattern.
* `src/chapters/ch9/plotting/error_band_plotter_neural_one_dim_regression.py`
  -- assumed to delegate to the already-implemented
  `src/core/plotting_rl/error_band_moving_average.plot_error_band_moving_average`,
  mirroring `src/chapters/ch8/plotting/error_band_plotter_parking.py`'s
  own delegation.
* `run/ch9/runner_linear_fitter.py`, `runner_plot_single_rbf.py`,
  `runner_radial_basis_1d_line_only_mini_batch.py`,
  `runner_radial_basis_3d_function.py`,
  `runner_trainer_neural_one_dimensional.py` -- `main()` signatures per
  "Runner coverage" above.

Other flagged items (carried over from `ch9-analysis.md`, not resolved
by this agent since they are implementation choices):

* `RunnerLinearFitter`'s Java `ch11()` output-path bug should NOT be
  reproduced; no test here depends on any specific save path.
* `RbfNetwork.loss()` remains untested (matching Java, which never
  calls it from any ch9 runner/test either).
* Whether `OutputCalculator` keeps the literal Java capitalization
  (`OutPutCalculator`) is an open, low-stakes naming call for
  `chapter-converter` -- see above.
