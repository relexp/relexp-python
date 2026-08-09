# Chapter 2 Test Notes (python-test-writer)

No production Python code exists yet (`src/`, `run/` are empty package
skeletons only). All tests below therefore currently fail at import time
with `ModuleNotFoundError` for the not-yet-created production module —
this was verified with `pytest --collect-only` and is expected/correct at
this stage of the pipeline (core-converter and chapter-converter run
next). All 12 test modules parse and collect without syntax errors.

## Repo-structure note (read first)

The outer repo root (`C:\PythonCode\relexp-python`) has its own
`pyproject.toml` with `pythonpath = ["."]`, but this chapter's whole
translation (per this run's explicit path override) lives under
`C:\PythonCode\relexp-python\claude`. If pytest resolves that outer
`pyproject.toml` as its ini-root, `.` would point at the outer repo root,
not here, and `import src...` / `import run...` would fail even after
production code exists. Added `claude/conftest.py` (test infrastructure,
not production code) that inserts this directory onto `sys.path`
explicitly so imports resolve regardless of which ini file pytest picks
up. Flag to reviewer: consider adding a local `pyproject.toml`/`pytest.ini`
under `claude/` for a more standard fix if this session's directory
layout becomes permanent.

## Package skeleton created

Created empty `__init__.py` files (no logic) for the package structure
implied by CLAUDE.md, so import paths below resolve as soon as
core-converter/chapter-converter add real modules:

```
src/__init__.py
src/core/__init__.py
src/core/gadget/__init__.py
src/core/gadget/math/__init__.py
src/core/gadget/training/__init__.py
src/core/util/__init__.py
src/chapters/__init__.py
src/chapters/ch2/__init__.py
src/chapters/ch2/domain/__init__.py
src/chapters/ch2/domain/fitting/__init__.py
src/chapters/ch2/domain/parameter_fitting/__init__.py
src/chapters/ch2/impl/__init__.py
src/chapters/ch2/impl/parameter_fitting/__init__.py
src/chapters/ch2/impl/function_fitting/__init__.py
src/chapters/ch2/factory/__init__.py
src/chapters/ch2/plotting/__init__.py
run/__init__.py
run/ch2/__init__.py
```

## Required production module paths / API contracts (specification)

These tests fix the module paths and function/class signatures that
core-converter and chapter-converter must implement. Decisions made where
the analysis left ambiguity:

* `src/core/gadget/math/bucket_finder.py` — `BucketFinder` with
  **named factory constructors** `BucketFinder.closed(low, high,
  bucket_size)` and `BucketFinder.open_closed(low, high, bucket_size)`
  (replacing Guava `Range.closed`/`Range.openClosed`), and
  `get_bucket(value) -> int | None`. `bucket_size <= 0` must raise
  `ValueError`.
  **Important non-literal-translation note**: Java's cast of
  `(int)(+Infinity)` silently saturates to `Integer.MAX_VALUE`, which is
  *how* `FitterSingleParameter`'s `Range.openClosed(-inf, inf)` ends up
  mapping every finite input to the same bucket. Python's `int()`/
  `math.floor()` raise `OverflowError` on infinite input, so this must
  not be ported literally — implementation should special-case an
  infinite lower bound to return a single constant bucket. Tests only
  assert "all finite values map to the same bucket," not a specific
  index, so this is safe to implement however is cleanest.
* `src/core/gadget/training/train_data.py` — `TrainData` with
  `empty()`, `add_list_in(input, output)`, `n_samples()`,
  `input_as_list(i)`, `output(i)`. `create_batch`/`clear`/`to_string`
  intentionally not required (unused by ch2, per analysis).
* `src/core/util/math_util.py` — `sigmoid(x)` and `clip(x, min_value,
  max_value)`. Chose to combine both into one `math_util.py` module
  (analysis left this as `math.py`/`sigmoid.py`/undecided) — named
  `math_util` specifically to avoid shadowing the stdlib `math` module
  when imported nearby.
* `src/chapters/ch2/domain/fitting/fitting_parameters.py` —
  `FittingParameters` **must be a frozen dataclass** with fields
  `learning_rate, nof_iterations, default_memory_value, range, delta_x,
  margin`, and method `get_x_list(n_points) -> list[float]` (linspace
  semantics: `n=0 -> []`, `n=1 -> [start]`). Frozen so
  `dataclasses.replace(params, learning_rate=lr)` is the translation of
  Java's Lombok `@With` (`par0.withLearningRate(lr)`) — tests rely on
  this directly rather than requiring bespoke `with_learning_rate()`
  methods (chapter-converter may still add such convenience methods, but
  tests don't require them).
* `src/chapters/ch2/domain/fitting/tabular_memory.py` — `TabularMemory`
  with `of(parameters)`, `read(index)`, `write(index, value)`, `size()`.
* `src/chapters/ch2/domain/fitting/memory_fitter.py` —
  `MemoryFitterOutput` with `of(bucket_finder, parameters)`,
  `fit(data)`, `read(value)`, and a `.memory` attribute (`TabularMemory`).
  `fit` must **skip** (not raise) samples whose input has no bucket;
  `read` must **raise `ValueError`** for a value with no bucket
  (asymmetry preserved from Java, see analysis section 6).
* `src/chapters/ch2/domain/parameter_fitting/learning_rate_fitting_results.py`
  — `LearningRateFittingResults` with `empty()`, `add(lr, outputs)`,
  `get_outputs(lr) -> list[float] | None` (returns `None` for a missing
  key, mirroring Java `Map.get`, not a raise).
* `src/chapters/ch2/impl/parameter_fitting/fitter_single_parameter.py`
  — `FitterSingleParameter` with `of(parameters)`, `fit(data)`,
  `read(value)`.
* `src/chapters/ch2/impl/function_fitting/fitter_function_output.py` —
  `FitterFunctionOutput` (with `FitterOutCalculator` folded in per
  analysis section 9) with `get_memory()`, `fit(data)`, **`read(x:
  float)`** (no clipping, can raise) and **`read_list(xs: list[float])`**
  (clips each value into `[-range, range - margin]` first, never raises
  for that reason). Chose two distinctly-named methods instead of a
  single overloaded `read` (Python has no method overloading by type;
  the two behave meaningfully differently re: clipping/raising, so
  conflating them under one name with `isinstance` branching seemed less
  clear).
* `src/chapters/ch2/factory/fitting_parameters_factory.py` —
  `produce_default() -> FittingParameters` with the exact Java defaults
  (lr=0.1, nofIterations=100, defaultMemoryValue=0.0, range=10.0,
  deltaX=1.0, margin=0.2).
* `src/chapters/ch2/factory/fitter_function_factory.py` —
  `produce_output(parameters) -> FitterFunctionOutput`.
* `src/chapters/ch2/factory/training_results_generator.py` —
  `get_training_results(par0, learning_rates) -> LearningRateFittingResults`,
  plus module constants `OUTPUT_TARGET = 1.0` and `START_W = 0.0`. Per
  series: length `nof_iterations + 1`, first element `START_W`, each
  learning rate trained from a **fresh** `FitterSingleParameter`.
* `src/chapters/ch2/plotting/single_parameter_fitting_plotter.py` —
  `plot_single_parameter_fitting(results, learning_rates, ax=None) ->
  Axes`: one line per learning rate (x = iteration index, y = fitted
  value), legend label = `str(learning_rate)`, xlabel `"Iteration"`,
  ylabel `"w"`.
* `src/chapters/ch2/plotting/sigmoid_fitting_plotter.py` — new file (no
  direct Java class; Java builds these charts inline in
  `RunnerSigmoidFunctionFitter`/`RunnerPlotSigma`). Generic
  `plot_xy_line(x_list, y_list, ax=None, xlabel="x", ylabel="y",
  label=None) -> Axes`, reusable for both the true-sigmoid reference plot
  and the fitted/staircase approximation, so both can be overlaid on one
  `Axes` for visual comparison.
* `run/ch2/runner_fitter_single_parameter.py`,
  `run/ch2/runner_sigmoid_function_fitter.py`,
  `run/ch2/runner_plot_sigma.py` — each expected to expose a `main(...)`
  function (Python analogue of `public static void main`) whose keyword
  parameters default to the same book-scale constants the Java runner
  hard-codes (e.g. `nof_iterations=51`, `n_epochs=1000`, `n_points=1000`,
  `n_samples=1000`), overridable by keyword, plus `show: bool = True` to
  suppress `plt.show()` in tests. This is a **deliberate, documented
  assumption** flagged for chapter-converter — if a different convention
  is preferred, that's a legitimate judgment call to revisit with
  python-reviewer, not a reason to drop runner coverage.

## Java tests translated (near-verbatim)

* `TestFitterSingleParameter.whenFitted_thenCorrect` →
  `tests/chapters/ch2/test_fitter_single_parameter.py::test_when_fitted_then_correct`
* `TestFunctionFitter.whenFitted_thenCorrect` →
  `tests/chapters/ch2/test_function_fitter.py::test_when_fitted_then_correct`

Both kept the same tolerances (`TOL=1e-3`), iteration counts (1000), and
fixed/deterministic data as the Java originals.

## Additional tests added

* **BucketFinder** (`tests/core/gadget/math/test_bucket_finder.py`):
  closed-range bucket indices (regression-pinned to the exact 0/10/20
  split `TestFunctionFitter` relies on), floor-within-bucket behavior,
  out-of-range → `None`, closed-range inclusive endpoints, open-closed
  excludes-lower-endpoint, infinite-range single-bucket property,
  non-positive bucket size → `ValueError`.
* **TrainData** (`tests/core/gadget/training/test_train_data.py`):
  empty/add/order preservation, and a mutable-default-argument regression
  test (`TrainData.empty()` instances must not share state).
* **math_util** (`tests/core/util/test_math_util.py`): sigmoid closed
  form/symmetry/saturation, clip clamping/inclusive-bounds.
* **FittingParameters** (`tests/chapters/ch2/test_fitting_parameters.py`):
  default factory values, `get_x_list` linspace semantics (including
  n=0/n=1 edge cases), frozen-dataclass immutability,
  `dataclasses.replace` roundtrip.
* **TabularMemory** (`tests/chapters/ch2/test_tabular_memory.py`):
  default-value read, write/read/overwrite, `size()` counts distinct
  buckets only.
* **MemoryFitterOutput** (`tests/chapters/ch2/test_memory_fitter.py`):
  exact delta-rule numeric checks (single update and closed-form after N
  updates — catches wrong learning-rate placement / wrong update
  ordering), out-of-range `fit` skips silently, out-of-range `read`
  raises, per-bucket isolation, multi-sample-per-`fit()`-call
  independence.
* **FitterSingleParameter** (`tests/chapters/ch2/test_fitter_single_parameter.py`):
  Java test plus a learning-rate-convergence-speed comparison and an
  explicit "single infinite bucket is input-independent" test.
* **FitterFunctionOutput** (`tests/chapters/ch2/test_function_fitter.py`):
  Java test plus: single-value `read` out-of-range raises;
  `read_list` clipping behavior (the `range - margin` upper-bound-only
  asymmetry from `FitterOutCalculator`, per analysis section 6);
  `read_list` order/length preservation.
* **LearningRateFittingResults** (`tests/chapters/ch2/test_learning_rate_fitting_results.py`):
  empty/add/roundtrip/independence/missing-key-returns-None.
* **TrainingResultsGenerator** (`tests/chapters/ch2/test_training_results_generator.py`):
  series length (`nof_iterations + 1`), starts at `START_W`, exact
  closed-form delta-rule values per iteration per learning rate, fresh-
  fitter-per-learning-rate check, and higher-learning-rate-converges-
  faster (the chapter's core educational claim).

## Plotting coverage

`tests/chapters/ch2/test_plotting.py` (Matplotlib `Agg` backend, no
display required):
* `plot_single_parameter_fitting`: one line per learning rate; line data
  matches `TrainingResultsGenerator` output exactly; axis labels
  `"Iteration"`/`"w"`; legend labels equal `str(learning_rate)` per line,
  in order.
* `plot_xy_line`: reproduces supplied x/y data exactly; axis labels
  configurable; supports overlaying a second series on a shared `Axes`
  (needed for the fitted-vs-true-sigmoid comparison chart).

## Runner coverage

`tests/chapters/ch2/test_runner_smoke.py`: import checks for all three
runners, plus small-workload (`nof_iterations=5`, `n_epochs=5`,
`n_points=10`, `n_samples=10`, `show=False`) smoke runs that must
complete without raising. Full book-scale execution (1000 epochs × 1000
samples for `RunnerSigmoidFunctionFitter`; 51 iterations for
`RunnerFitterSingleParameter`) is intentionally NOT exercised in this
test suite per the "no long book-scale experiments in ordinary tests"
guidance — this is a documented limitation, not an oversight. The
`main(**overrides)` signature these tests assume is a specification
decision (see above), not something discovered from existing code.

## Core coverage

`tests/core/gadget/math/test_bucket_finder.py`,
`tests/core/gadget/training/test_train_data.py`,
`tests/core/util/test_math_util.py` — see "Additional tests added" above.
Kept intentionally minimal, matching only what ch2 needs (per
ch2-analysis.md section 4/10): no `create_batch`, no `RandUtil`,
`ListUtil`, or `ConditionalsUtil` translations/tests, since the analysis
explicitly recommends against porting that Java ceremony.

## Unresolved ambiguities / decisions flagged for chapter-converter & python-reviewer

1. **`BucketFinder` infinite-bound handling**: must not literally port
   Java's `(int)(+Infinity)` overflow-to-`MAX_VALUE` trick (raises
   `OverflowError` in Python). Tests only pin the externally observable
   "single bucket for all finite inputs" behavior for the open-closed
   infinite-range case, leaving the internal implementation free.
2. **`read` vs `read_list` naming** on `FitterFunctionOutput`: Java
   overloads `read` by parameter type (`double` vs `List<Double>`);
   Python translation here uses two distinct names since the behavior
   differs meaningfully (clipping vs. raising). Flag to python-reviewer
   in case a different naming convention is preferred elsewhere in the
   codebase.
3. **`FittingParameters` as a frozen dataclass**: chosen so
   `dataclasses.replace` covers Java's Lombok `@With`; if
   chapter-converter also wants explicit `with_learning_rate`/
   `with_nof_iterations` convenience methods for closer 1:1 readability
   with the Java runners (`par0.withNofIterations(NOF_ITERATIONS)`),
   that's additive and won't break these tests.
4. **Runner `main(**overrides)` signature**: entirely a test-writer
   specification (no Java precedent for parameterized/testable mains,
   since Java's `main` takes only `String[] args`). This is the biggest
   assumption in this test suite — flagged explicitly for
   chapter-converter to confirm or push back on via python-reviewer.
5. **`math_util.py` module name**: analysis left the exact filename open
   (`math.py` vs `sigmoid.py`); chose `math_util.py` to avoid colliding
   with the stdlib `math` module name and to mirror Java's combined
   `MathUtil`/`SigmoidFunctionsUtil` need (ch2 needs both `clip` and
   `sigmoid`).
6. **conftest.py sys.path shim**: added purely as test infrastructure to
   make imports resolve given the outer repo's separate
   `pyproject.toml`/`pythonpath` config; flagged for reviewer to decide
   whether a permanent local `pyproject.toml` under `claude/` is a
   cleaner long-term fix.

## Verification performed

Ran `pytest --collect-only -q tests/` from `claude/`: all 12 test modules
parse with no syntax errors; 11 fail collection with `ModuleNotFoundError`
for not-yet-created production submodules (expected — production code
does not exist yet); `test_runner_smoke.py` collects its 6 tests cleanly
since it imports production modules lazily inside test bodies via
`importlib`, not at module scope.
