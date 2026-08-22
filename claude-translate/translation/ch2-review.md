# Chapter 2 Review (python-reviewer)

## Overall status

**PASS**

## Test status

`python -m pytest tests/ -v` from `C:\PythonCode\relexp-python\claude`:
**65 passed, 0 failed** (no skips, no xfails). Covers `src/core` (bucket
finder, train data, math_util), all ch2 domain/impl/factory classes,
`LearningRateFittingResults`, `TrainingResultsGenerator`, both plotting
modules, and runner smoke tests.

The one previously-failing test
(`test_read_list_preserves_order_and_length`) was correctly diagnosed and
fixed by `python-fixer` in iteration 1 — the training x was changed from
`10.0` to `9.9` to avoid the structurally-unreachable edge bucket created
by `read_list`'s `[-range, range - margin]` clip interacting with a
training sample placed exactly on the closed range's upper boundary. I
re-verified this independently against
`FitterOutCalculator.produceOutput` (`MathUtil.clip(x, -range, range -
margin)`) and `BucketFinder.closed`/`.contains` semantics in the Java
source — the reasoning holds: this is a real, language-independent
property of the algorithm, not a Python defect, and no Java test
exercises that boundary case. No further action needed.

## Runner status

All three runners in `run/ch2/` were executed directly (Matplotlib `Agg`
backend), both at reduced smoke scale and at full book scale:

* `runner_fitter_single_parameter.main()` (default: 51 iterations, LRs
  `[0.1, 0.2, 0.4, 0.8]`) — produces 4 lines of length 52 each; final
  values `0.9954 / 0.99999 / ~1.0 / 1.0` for increasing learning rates —
  correctly reproduces the "higher LR converges faster toward target
  1.0" behavior.
* `runner_sigmoid_function_fitter.main()` — ran at both smoke scale
  (`n_epochs=5, n_points=10, n_samples=10`) and a larger scale
  (`n_epochs=200, n_samples=300, n_points=50`); output values trace an
  S-shaped curve from ~0 to ~1 as expected of a bucketed sigmoid fit.
* `runner_plot_sigma.main()` — produces the raw sigmoid reference curve
  correctly.

All three import cleanly, construct the intended objects, execute
training/evaluation, and return the `Axes` they drew on. `plt.show()` is
correctly gated behind `show=True`.

## Plotting status

Semantic parity with Java confirmed:

* Single-parameter chart: x = iteration (0..nof_iterations), y = fitted
  scalar `w`, one line per learning rate, legend label = LR string,
  matches `ManyLinesChartCreatorFactory`/`SingleParameterFittingPlotter`.
* Sigmoid/fitted chart and raw-sigmoid chart: x = input value over
  `[-range, range+margin]`, y = (fitted or true) output — matches
  `RunnerSigmoidFunctionFitter`/`RunnerPlotSigma`. Both share
  `plot_xy_line`, enabling the fitted-vs-true overlay comparison the
  book intends, which Java achieves via two separate saved PNGs.
* Java's XChart-specific tick-decluttering (`reduceXAxisTicksClutter`)
  was not ported — correctly out of scope per CLAUDE.md ("exact visual
  styling does not need to match").
* Axis labels/legends all present and correctly worded ("Iteration"/"w",
  LR-value legend strings).

## Findings

1. **[Low severity / trivial effort] No `.png` output side effect.**
   Java's runners always save a chart file under `pathpic.ch2` via
   `ChartSaver`; the Python runners only call `plt.show()` (gated by
   `show=True`) and return the `Axes`, with no `fig.savefig(...)` call
   anywhere. This was flagged as an open decision by `chapter-converter`
   in `ch2-conversion-notes.md` rather than resolved. It's a legitimate,
   documented design choice (CLAUDE.md deprioritizes porting the
   `.properties`-based `PathPicsConfig` plumbing), and no test currently
   requires a saved file, so this does not block PASS. If book-reader
   parity of "runner always produces a PNG on disk" matters, add one
   `fig.savefig(...)` call per plotting function/runner under a
   `run/ch2/output/` directory — a few lines, no architecture change.

2. **[Low severity / trivial effort] No local `pyproject.toml`/`pytest.ini`
   under `claude/`.** Import resolution currently depends on
   `claude/conftest.py` manually inserting `claude/` onto `sys.path`
   because the outer repo's `pyproject.toml` (`C:\PythonCode\relexp-
   python\pyproject.toml`, `pythonpath = ["."]`) would otherwise resolve
   `.` to the wrong directory. This works today (`configfile: pyproject.toml`
   from the outer root, `conftest.py` compensates) but is a bit fragile —
   a local `claude/pyproject.toml` with its own `pythonpath = ["."]` would
   be the more standard fix and let `conftest.py`'s sys.path shim be
   removed. Purely structural, not a correctness issue; flagged for
   awareness, not blocking.

3. **[Informational, no action needed] `read` vs `read_list` naming on
   `FitterFunctionOutput`.** Java overloads `read` by parameter type
   (`double` vs `List<Double>`); Python cannot, so two distinct method
   names are used. This is a reasonable, well-documented translation
   choice (Python has no overloading, and the two methods have
   meaningfully different semantics — one can raise, one always clips).
   No change recommended.

No correctness, algorithmic, or dependency-structure defects were found.
No accidental duplication of core code inside the chapter package, no
circular imports, no dependency on later chapters, no dead code, no
leftover Java-style boilerplate (getters/setters/interfaces) beyond what
is justified for readability against the Java original.

## Final recommendation

Chapter 2 is a faithful, well-documented, fully tested translation of the
Java reference. The delta-rule update, bucket semantics (including the
asymmetric closed vs. open-closed ranges and the fit-skips/read-raises
asymmetry), the single-infinite-bucket special case for
`FitterSingleParameter`, the exact `[-range, range-margin]` clip
asymmetry in `read_list`, and all three runners' observable behavior are
preserved. Plotting captures the same quantities, axes, and educational
meaning as the Java charts, modulo intentionally-out-of-scope XChart
styling and PNG-saving. The two open findings above are minor, optional
follow-ups, not defects — **PASS**, no fixer loop required.
