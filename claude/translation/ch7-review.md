# Chapter 7 Review (python-reviewer)

## Overall status

**PASS**

## Test status

- `pytest tests/chapters/ch7 -q` -> **100 passed**, 0 failed, 0 skipped (1
  benign `RuntimeWarning` about >20 open matplotlib figures across the
  session, not a test failure).
- `pytest tests/core -q` -> **187 passed**.
- `pytest tests/chapters/ch6 -q` -> **117 passed, 1 skipped** (unchanged
  from the pre-ch7 baseline; confirms the `error_band_plotter` promotion
  to `src/core/plotting_rl/` did not regress chapter 6).
- Full suite, `pytest tests -q`, deselecting the one known pre-existing
  flaky ch4 test (`test_trainers_road.py::test_ql_non_fail_state_learns_the_expected_value[0-0-↑--2.0]`,
  documented at length in `ch7-fix-log.md` as an unseeded-global-`random`
  flake inherited from Java's equally-unseeded `Math.random()`, reproduced
  with chapter 7 completely absent from the tree, therefore not a chapter
  7 regression): **835 passed, 1 skipped, 1 deselected** -- no regressions
  anywhere in the repository.
- The full-scale 10,000-episode hard-coded-fail regression test (ported
  verbatim from `TestTrainerOneStepTdQLearningWithSafetyHardCodedFails.java`,
  intentionally not shrunk) passes all three assertions: min `N_STEPS` > 4
  (start (0,1)), min `N_STEPS` > 3 (start (5,1)), average `RETURN` > 50.0.

## Runner status

All three `run/ch7` runners were executed directly (not just via smoke
tests) with reduced episode/sample counts and `show=False`, confirming
real end-to-end behavior:

- `runner_hard_coded_fail.main(n_episodes=50)` -> trains, returns
  `(dependencies, trainer, axes)` with 5 axes; safety layer stays fixed at
  9 entries as expected.
- `runner_learned_fail.main(n_episodes=300, n_episodes_fewer=50)` ->
  trains, returns 5 axes for both the full and "fewer iterations" plot
  sets; verified the `SIZE_MEMORY` trajectory is monotonically
  non-decreasing (`[1,2,3,4,4,5,6,6,6,6,...]`, final size 6) and the
  "fewer" recorder has exactly 50 entries, matching the copy-not-retrain
  construction documented in the analysis/conversion notes.
- `runner_hard_coded_fail_avg_return_vs_learning_rate_and_prob_random.main(n_episodes=20, n_samples=3, learning_rates=(0.1,0.5), prob_starts=(0.5,1.0))`
  -> runs the sweep, returns `(results, ax)`; 2 lines plotted, legend
  labels `['0.1', '0.5']`, x-label "Initial probability of random
  action", y-label "Average return" -- matches Java's
  `RunnerHardCodedFailAvgReturnVsLearningRateAndProbRandom` semantics
  exactly.

Every Java runner under `src/run/java/ch7` (`RunnerHardCodedFail`,
`RunnerLearnedFail`, `RunnerHardCodedFailAvgReturnVsLearningRateAndProbRandom`)
has a corresponding, working Python runner under `run/ch7`.

## Plotting status

Compared `ChartPlotterSafe.java` against `grid_plot_show_and_save_safe.py`
directly:

- Policy heat map, value heat map -- same semantics as chapter 4, reused
  via `GridAgentPlotter` unchanged.
- `RETURN` / `N_STEPS` -- windowed mean +/- std vs. episode index, reused
  via ch4's `plot_progress_measure` unchanged.
- `SIZE_MEMORY` -- the chapter-specific safety-memory-growth curve.
  `python-test-writer` found and documented a real discrepancy between
  `ch7-analysis.md`'s description ("raw, unwindowed") and the actual Java
  source: `PlotterProgressMeasures.plotAndSaveNoFiltering` is **not**
  literally unwindowed -- it routes through the same
  `ErrorBandData.of(trajectory, nWindows)` machinery as `plotAndSave`,
  just with `MANY_WINDOWS=100` instead of `N_WINDOWS=10` ("little
  filtering", not "no filtering"). The implemented Python
  `plot_progress_measure_no_filtering` correctly mirrors this actual Java
  behavior (100-bucket windowed mean/std, verified directly: `min(100,
  len(y))` points vs. `min(10, len(y))` for the windowed variant on the
  same data). This is a faithful translation of the real Java behavior,
  not of the analysis doc's mistaken paraphrase -- correctly resolved.
- Sweep runner's error-band plot -- same x/y axes, one curve per learning
  rate, mean +/- std band, legend, markers -- matches
  `RunnerHardCodedFailAvgReturnVsLearningRateAndProbRandom`'s XChart
  output semantically.

No omitted plots; all panel counts (5 axes for the two single-run
runners) match Java's `showAndSavePlots` call sequence exactly.

## Findings

No correctness, structural, or fidelity defects were found. Two purely
cosmetic/naming observations, neither blocking:

1. **Severity: trivial / cosmetic.** `plot_progress_measure_no_filtering`'s
   name (and its Java counterpart `plotAndSaveNoFiltering`) is a mild
   misnomer for what is actually "windowed with 100 buckets instead of
   10," as `python-test-writer` already flagged in its own notes. Kept
   for traceability to the Java method name, consistent with this
   project's established precedent of keeping literal-if-imprecise
   Java-derived names (e.g. `run/ch6/runner_plot_error_state10_...`).
   Estimated effort: trivial (rename + docstring tweak), but not
   recommended -- the current docstrings already document the true
   behavior accurately, so renaming would only affect discoverability,
   not correctness. No action needed.
2. **Severity: informational, not a chapter 7 issue.** The pre-existing
   flake in `tests/chapters/ch4/test_trainers_road.py` (unseeded global
   `random`, matching Java's own unseeded `Math.random()`-based
   `RandUtil`) is still present and was reproduced independently of
   chapter 7 in this review's own full-suite run. It is out of scope for
   this chapter's review per the task instructions, noted here only for
   completeness. No chapter 7 action needed.

No other findings. Every behavioral subtlety flagged in
`ch7-analysis.md` section 6/10 (the two-different-Q-value-keys
mechanism, the `n_memory`-captured-after-fail-learner-update ordering,
the nine hard-coded fail pairs, the `-1` penalty vs. core's `+1.0`
default, the 10%-decay end-fractions, the "fewer iterations" recorder's
copy-not-retrain construction, the `error_band_plotter` promotion to
core) was verified directly against both the Java source and the running
Python code, and all are implemented correctly.

## Final recommendation

Chapter 7 is ready to use as the Python equivalent of the Java book code.
The safety-layer mechanism (proposed-vs-corrected action distinction, the
two independent Q-value writes on different keys, the active/passive
fail-learner distinction, and the SIZE_MEMORY progress measure) is
translated faithfully and idiomatically; the `error_band_plotter`
promotion from `chapters.ch6` to `core.plotting_rl` was done cleanly with
no duplication and no regression to chapter 6; all runners execute
end-to-end and produce the expected plots; and the full test suite (835
tests outside the one pre-existing, chapter-4-scoped, Java-inherited
flake) passes.
