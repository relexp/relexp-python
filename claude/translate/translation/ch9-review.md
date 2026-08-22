# Chapter 9 Review (Python vs. Java)

Reviewer: python-reviewer (final review pass, after analyze -> test-write ->
core-convert -> chapter-convert -> fix loop).

## Overall status

**PASS**

Chapter 9 is a faithful, runnable, well-documented Python translation of
the Java function-approximation toolbox chapter. All formulas were
independently re-derived from the Java source and checked bit-for-bit
against the Python implementation (not just re-read from the conversion
notes); every runner was actually executed; the full test suite was
re-run from scratch. No correctness defects were found. The only
material issue is a performance one (finding 1), which affects
usability at book scale but not correctness.

## Test status

* `pytest tests/chapters/ch9/ -v` -- **96 passed**, 0 failed, 0 skipped
  (re-run independently, not just trusted from `ch9-fix-log.md`).
* `pytest tests/ -q` (full suite) -- **1090 passed, 1 skipped**, 0
  failed. No regressions anywhere else in the repo.
* `pytest tests/chapters/ch8/ -q` -- **136 passed** -- confirms the
  promotion of ch8's moving-average error-band algorithm into
  `src/core/plotting_rl/error_band_moving_average.py` (reused by ch9)
  left chapter 8's own behavior/tests completely unaffected.
* `pytest tests/core/gadget/training/ -q` -- **34 passed** -- the
  unified `Weights` class and `TrainData`/`TrainDataErr` extensions
  check out independently.
* Manually re-verified (outside pytest) that the unified `Weights`
  class, the RBF kernel/normalization formulas, and the dead-ReLU
  mechanism behave as documented -- see Findings section for details.

## Runner status

All 5 Java runners have Python equivalents under `run/ch9/`, and all 5
were actually executed (`MPLBACKEND=Agg`, small-to-moderate workloads):

| Runner | Executed | Result |
|---|---|---|
| `runner_linear_fitter` | yes, defaults | converges: errors[0]=10.535 -> errors[-1]=0.421 |
| `runner_plot_single_rbf` | yes, defaults | 3 lines plotted, y-label "Activation" |
| `runner_radial_basis_1d_line_only_mini_batch` | yes, n_fits=1000 | runs cleanly, weights vary sensibly with kernel center |
| `runner_radial_basis_3d_function` | yes, n_fits=5 (11.5s); n_fits=500 default extrapolated to ~18-19 min (see Finding 1) | runs correctly at reduced scale |
| `runner_trainer_neural_one_dimensional` | yes, defaults (n_iter=100) | converges: loss 32.7 -> 0.22, pred(1)=1.76, pred(10)=9.91 |

All five import cleanly, construct the intended objects, train/evaluate,
and return `Axes` for plotting as required by `CLAUDE.md`'s plotting
convention (no runner reproduces Java's XChart-saving side effects,
which is the established, intentional pattern for this codebase).

## Plotting status

Compared against `ch9-analysis.md` section 8 and the Java source
directly for all five runners:

* Linear-fitter scatter+line and per-epoch error curve (x="Iteration",
  y="Loss") -- matches.
* Single-RBF-kernel activation curve (3 sigma lines, y="Activation") --
  matches, **and** the kernel-center detail was independently
  re-verified against `ArrayCreatorUtil.createArrayFromStartAndEnd`
  (`C:\JavaCode\relexp-java\src\main\java\core\foundation\util\collections\ArrayCreatorUtil.java`
  lines 37-51): when `length==1` the method returns `array[0]=start`,
  confirming the chapter-converter's correction of the original
  analysis document is right -- the kernel is centered at **x=0**, not
  x=3 (`RunnerPlotSingleRbf.java` calls
  `createArrayFromStartAndEndWithNofItems(0d, MAX_X, nKernels=1)`).
* RBF 1D correlation + kernel-weight charts -- matches (Ref/RBF line
  pair; x="x"/y="w" scatter of learned weight per kernel center).
* RBF 2D dual heat maps (`data[yi][xi]` grid orientation preserved,
  correct for `pcolormesh(xs, ys, grid)`) -- matches.
* Neural correlation curve + LOSS/PRED1/PRED10 moving-average error
  bands (x="Iteration") -- matches; the promoted
  `plot_error_band_moving_average` helper produces the same
  filter/band construction as Java's `ErrorBandData`.

No expected plot was omitted; no plotted quantity's meaning was altered.

## Findings

### 1. `RunnerRadialBasis3dFunction` is impractically slow at book-scale defaults

* **Severity**: Medium-High (usability, not correctness)
* **Effort**: Medium (vectorize) / trivial (document or lower default)
* **Issue**: `src/core/nextlevelrl/radial_basis` (`Kernel.activation`,
  `Kernels._get_activation_of_single_input`, `WeightUpdater`) is pure
  Python with no NumPy vectorization. Measured directly: 10 fits of the
  400-kernel / 2500-grid-point 2D setup took 22.2s (2.22s/fit).
  Extrapolated to the runner's actual default (`n_fits=500`, matching
  Java's `N_FITS=500`), that is **~18-19 minutes** for one run of
  `python -m run.ch9.runner_radial_basis_3d_function`. This core
  package is also the shared RBF implementation chapters 11/14 will
  reuse per `ch9-analysis.md`, so the cost is not contained to this one
  runner. `ch9-conversion-notes.md` already flags this as a "possible
  future opportunity," but it is understated there ("noticeably
  slower" undersells an 18-minute wait).
* **Recommended fix**: vectorize the hot path (`Kernel.activation` /
  `Kernels._get_activation_of_single_input` / `Activations.calculate_activations`
  / `WeightUpdater`) with NumPy arrays, since this is core code reused
  by later chapters and the payoff compounds. If deferred, at minimum
  add a runtime-expectation note to the runner's docstring so a reader
  isn't left wondering if the process has hung.

### 2. The hand-rolled neural network has no shared home for chapter 12

* **Severity**: Low (not a ch9 defect; a foreseeable duplication risk)
* **Effort**: N/A for ch9 (deferred decision, out of this review's scope)
* **Issue**: `SimpleNeuralNet` (`src/chapters/ch9/factory/neural_net_builder.py`)
  is chapter-local. Per `ch9-analysis.md` section 4, chapter 12's
  inverted-pendulum agent is DL4J's other consumer and will face the
  identical "no established Python NN pattern" question that chapter 9
  just answered. Unlike `core.nextlevelrl.radial_basis` (correctly
  promoted to `src/core/`), there is no equivalent shared home for a
  small hand-rolled NumPy net, so chapter 12's translation is likely to
  either duplicate this code or invent a second, slightly different
  version.
* **Recommended fix**: no action needed now; flag for whoever analyzes
  chapter 12 to decide whether to promote a shared
  `core.nextlevelrl.neural`-equivalent at that point, rather than
  duplicating `SimpleNeuralNet`.

### 3. Neural-runner "iteration" granularity differs visually from Java's, though outcomes match

* **Severity**: Low (documented, functionally verified equivalent)
* **Effort**: None needed
* **Issue**: Java's `RunnerTrainerNeuralOneDimensional` sub-batches
  within each outer iteration (`BATCH_SIZE=10` mini-batches via
  `ListDataSetIterator`, i.e. 10 gradient steps per outer "iteration"),
  while Python's `SimpleNeuralNet.train_step` performs exactly one
  full-batch Adam step per iteration. This is already documented in the
  runner's module docstring and `ch9-conversion-notes.md`. Verified
  independently that it does not break the demo: at the shared default
  (`n_iter=100`), `build_will_work()` still converges well (loss
  32.7 -> 0.22; predictions 1.76 and 9.91 against targets 1 and 10).
  Flagging only because a reader comparing the LOSS/PRED curve *shapes*
  side-by-side with the book's Java-generated figures will see a
  different convergence rate per x-axis unit (10x fewer effective
  optimizer steps per iteration), even though both networks "work" and
  both demonstrate the same dead-ReLU failure when misconfigured.
* **Recommended fix**: none required; already adequately documented.

### 4. No correctness defects found in the core algorithms

* **Severity**: N/A (positive finding, included for completeness)
* **Effort**: N/A
* Verified directly against Java source and/or by execution:
  * Linear-fitter gradient descent: plus-sign update, per-batch
    averaging (not per-full-data-set), `create_batch`'s
    without-replacement sampling, and `fit_and_return_error_per_epoch`'s
    "reference captured once before the loop, error recorded *before*
    each epoch's update" ordering -- all match
    `WeightUpdaterLinear.java`/`LinearFitter.java` exactly.
  * RBF kernel activation (`gamma = 1/(2*sigma^2)`,
    `exp(-sum(gamma*(x-center)^2))`) and the two-branch EPS
    normalization guard (`sum` vs. `sum+EPS` denominators) -- match
    `Kernel.java`/`Kernels.java` exactly, including the `WeightUpdater`
    per-kernel gradient formula and `RbfNetwork.fit`'s "no internal
    mini-batching, `_loss_sum` resets once per outer `fit` call" detail.
  * Dead-ReLU failure mode: independently confirmed the pre-activation
    is strictly negative for the documented `x>=0` domain under
    `build_will_fail()`'s all -0.1 init, and that all trainable
    parameters are bit-exact frozen after training (test tolerances
    `abs=1e-9`/`abs=1e-12`).
  * The chapter-converter's correction to the original analysis
    (`RunnerPlotSingleRbf`'s kernel center is x=0, not x=3) was
    independently re-verified against
    `ArrayCreatorUtil.createArrayFromStartAndEnd`'s `length==1` branch
    -- confirmed correct.
  * Java's `RunnerLinearFitter.ch11()` output-path bug is correctly
    **not** reproduced (Python runners return `Axes`, no save-path
    concept at all).

## Final recommendation

Chapter 9 is **ready to use as the Python equivalent of the Java book
code**. All runners execute correctly and produce the expected plots;
all tests pass (96/96 chapter tests, 1090/1090 full-suite tests, no
regressions); every algorithm/formula was independently checked against
the Java source and matches exactly, including several subtle details
(plus-sign gradient convention, two-branch normalization epsilon guard,
"error captured before update" ordering, dead-ReLU mechanism). The two
deliberate structural deviations (unifying Java's two `Weights` classes;
promoting ch8's moving-average error-band algorithm into shared core)
are both well-documented and verified not to have changed any observable
behavior in either chapter.

The only actionable follow-up is Finding 1 (RBF-3D runner performance at
book scale) -- worth a NumPy-vectorization pass before a reader
attempts the full `n_fits=500` run, but it does not block using the
chapter as-is, since smaller-scale runs (and the test suite) both work
correctly and demonstrate the same educational content.
