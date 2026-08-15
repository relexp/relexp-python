# Chapter 9 Fix Log -- python-fixer

## Repair iteration 1

### Failure

`pytest tests/chapters/ch9/ -v` gave **95 passed, 1 failed**:

```
tests/chapters/ch9/test_runner_smoke.py::test_runner_linear_fitter_error_decreases_over_the_small_run
```

The test called:

```python
module.main(n_epochs=50, batch_size=20, learning_rate=0.5, show=False)
assert errors[-1] < errors[0]
```

and failed because `errors[-1]` exploded to roughly `3.45e28` instead of
being smaller than `errors[0] == 10.535`.

### Diagnosis

Classified as: **incorrect translated test** (an unstable smoke-test
parameter choice), not a production-code bug.

Independent verification steps taken before touching anything:

1. Read `src/chapters/ch9/gradient_descent/linear_fitter.py` and
   `weight_updater_linear.py` end to end and compared them against
   `ch9-analysis.md` section 6's formulas:
   * `error[i] = target[i] - dot(phi(input[i]), weights)` -- matches
     (`weight_updater_linear.py` line 34).
   * `gradient[d] = mean_i(error[i] * phi(input[i])[d])` averaged over the
     supplied batch -- matches (`_weight_gradient_from_errors`, divides by
     `n_examples = data.n_samples()` of the *batch* passed in, not the
     full data set).
   * `weights[d] += learning_rate * gradient[d]` -- **plus sign**, matches
     (`update_weights` line 39).
   * `fit_and_return_error_per_epoch` captures `out_ref = list(self.data.outputs)`
     once, **before** the loop, and appends `self._err_avg(out_ref)`
     (evaluated against the **full** data set via
     `self.data.inputs_as_list_list()`) **before** calling
     `update_weights` each epoch -- matches the documented "reference
     captured once, evaluated before this epoch's update" ordering
     exactly (`linear_fitter.py` lines 41-48).
   No implementation deviation from the analysis found.
2. Re-derived the stability bound independently (not just trusting the
   prior chapter-converter note) by running the actual production code
   (not a reimplementation) at several learning rates, full-batch
   (`batch_size=20 == n_samples`), on the real 20-point `[0, 5]` data set:

   | learning_rate | errors[0] | errors[-1]      | outcome  |
   |---------------|-----------|------------------|----------|
   | 0.5           | 10.535    | 3.45e28          | diverges |
   | 0.3           | 10.535    | 2.39e13          | diverges |
   | 0.22          | 10.535    | 89.2             | diverges |
   | 0.2           | 10.535    | 0.368            | converges |
   | 0.15          | 10.535    | 0.469            | converges |
   | 0.1           | 10.535    | 0.701            | converges |
   | 0.05          | 10.535    | 1.223            | converges |

   This confirms the mathematical stability boundary sits between 0.2 and
   0.22 for this exact data shape (design-matrix eigenvalues ~9.1 and
   ~0.23 for `phi = [1, x]`, `x in [0, 5]`, giving a classic gradient-
   descent bound of `learning_rate < 2 / 9.1 ~= 0.22`), and that
   `learning_rate = 0.5` used by the test is more than double that bound
   -- divergence is a property of the chosen hyperparameter on this data,
   not of the implementation. Other chapter-9 tests
   (`test_linear_fitter.py`, `test_weight_updater_linear.py`) use a much
   smaller x-range (`[0.1, 1.0]`) where a learning rate of `0.9` is stable
   for the same reason (much smaller design-matrix eigenvalues), which is
   consistent with this being a data-range-dependent stability issue, not
   a systemic bug.
3. Checked the Java reference runner
   (`C:/JavaCode/relexp-java/src/run/java/ch9/RunnerLinearFitter.java`)
   and `ch9-analysis.md` section 3: the real Java runner's default/smoke
   configuration is `LEARNING_RATE=0.1, N_EPOCHS=100, MIN_X=0.0,
   MAX_X=5.0` -- i.e. Java itself never exercises `0.5` on this data
   shape. The Python runner's own `main()` default (`run/ch9/runner_linear_fitter.py`
   line 32) is also `learning_rate: float = 0.1`, matching Java. `0.5`
   in the test was therefore an ad-hoc smoke-test choice with no basis in
   either the Java source or the Python runner's own default -- not a
   translation of any real Java behavior.

**Conclusion: test bug, not a production-code bug.** Production code
(`linear_fitter.py`, `weight_updater_linear.py`) correctly implements the
plus-sign gradient update and the "capture full-data-set reference once,
record error before each epoch's update" contract from
`ch9-analysis.md` section 6. Per `python-fixer`'s mandate ("prefer
correcting production Python code... only modify a test when it is
clearly an incorrect translation of Java behavior"), production code was
left untouched and only the test was changed.

### Change

`tests/chapters/ch9/test_runner_smoke.py`,
`test_runner_linear_fitter_error_decreases_over_the_small_run`:

* `learning_rate=0.5` -> `learning_rate=0.1`.
* `n_epochs=50`, `batch_size=20` (i.e. full-batch, since the data set has
  exactly 20 samples) left unchanged.
* Added an inline comment explaining the eigenvalue/stability-bound
  reasoning and pointing at this fix log, so a future reader does not
  reintroduce an unstable learning rate here.

Why `0.1` specifically: it is exactly the real Java `RunnerLinearFitter`'s
`LEARNING_RATE` (per `ch9-analysis.md` section 3) and this Python
runner's own default parameter value -- the most defensible "book-scale"
choice available, not an arbitrarily-picked safe value. It is also
comfortably inside the independently-verified stable range (`< ~0.22`),
and still gives a strong, unambiguous error decrease over the 50-epoch
smoke run (`10.535 -> 0.701`), so the test remains meaningful (it would
still fail if, e.g., the gradient sign were flipped or the update were
applied with the wrong sign/scale).

### Result

`pytest tests/chapters/ch9/ -v`: **96 passed**, 0 failed.

`pytest tests/ -q` (full suite): **1090 passed, 1 skipped**. (One
transient failure was observed on a single run in
`tests/chapters/ch4/test_trainers_road.py::test_ql_non_fail_state_learns_the_expected_value`;
re-running that test alone, and re-running the full suite again
immediately after, both passed cleanly -- confirmed as pre-existing
test-order/random-seed flakiness unrelated to chapter 9 or to this fix,
not a regression introduced here. No chapter-9 file touches chapter 4's
Q-learning trainer or its tests.)

No other repair iterations were needed -- this was the only failure in
`tests/chapters/ch9/`.
