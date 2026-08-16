# Chapter 11 Fix Log (python-fixer)

## Failure

`python-reviewer`'s ch11 review (`claude/translation/ch11-review.md`, Finding 1)
reported that `tests/chapters/ch11/test_agent_evaluator.py` contains two
assertions of the form:

```python
assert evaluator.fraction_fails(N_EVALS) == pytest.approx(1.0)
```

(`test_fraction_fails_is_one_for_an_untrained_zero_weight_agent` and
`test_fraction_fails_uses_the_given_start_state_supplier_override`, both
with `N_EVALS = 10`), and that these fail roughly 40-55% of the time the
suite is run, i.e. the test is inherently flaky rather than pointing at a
production-code bug.

## Classification

**Incorrect translated test** (a test-writing defect introduced during the
Python port -- there is no Java equivalent for `AgentEvaluator` or its
tests, so no Java "ground truth" is being violated). Not a translation
error, numerical discrepancy, or RL-correctness bug in production code.

## Root cause -- confirmed independently before making any change

The fixture (`dependencies()`) builds a zero-weight `AgentLunar` (mean
actor output identically 0 everywhere) paired with
`StartStateSupplierRandomHeightZeroSpeed`, which draws the start height
`y0 ~ U(y_surface=0, y_max=5)` with zero initial speed. `fraction_fails`
runs the agent with `choose_action_no_exploration`, i.e. always applies
the deterministic mean action.

For a zero-weight actor, the mean action is exactly `0`. Force is clipped
to `[force_min=0, force_max=2]` kN, so the applied force is exactly `0` N,
and acceleration is exactly free-fall: `acc = (0 - m*g)/m = -g = -1.62
m/s^2` (mass cancels). With `dt=0.2`, the semi-implicit-Euler step used by
`EnvironmentLunar.step` gives, after `n` steps from rest:

* speed after step `n`: `v_n = -0.324 * n`
* position after step `n`: `y_n = y0 - 0.0324 * n * (n + 1)`

Landing (`y_n < 0`, i.e. `is_landed`) first happens at the smallest `n`
with `y0 < 0.0324 * n * (n+1)`. The landing is a **crash** (`is_fail`)
only if `|v_n| = 0.324*n > spd_limit_crash = 1.0`, i.e. `n >= 4`.

For `n <= 3` (landing speed `<= 0.972 m/s`, under the `1.0` crash limit)
the landing is safe. This happens whenever `y0 < 0.0324 * 3 * 4 = 0.3888`.
Since `y0` is drawn uniformly over `[0, 5]`, the probability of a **soft
landing** is `0.3888 / 5 = 0.07776` (~7.78%), so the true per-episode
**fail** probability is `1 - 0.07776 = 0.92224` (~92.2%), not 100%.

This was verified two independent ways before changing anything:

1. **Analytic derivation** above (closed-form free-fall physics, since
   force is exactly 0 for a zero-weight actor -- confirmed by reading
   `src/chapters/ch11/domain/agent/agent_lunar.py` (`read_actor` ->
   `ActorMemoryLunar.actor_mean_and_std`, zero weights -> mean 0) and
   `src/chapters/ch11/domain/environment/environment_lunar.py`
   (`step`/`acceleration`) and `lunar_parameters.py` (default
   `g=1.62, dt=0.2, spd_limit_crash=1.0, y_max=5`).
2. **Direct Monte Carlo simulation** using the actual production code
   (not a reimplementation), run from the repo root:

   ```
   ev.fraction_fails(20000)  # -> 0.9257
   ```

   matching the analytic 0.9222 within Monte Carlo noise.

With the true fail probability `p ~= 0.9222` and `N_EVALS = 10`
independent draws, the number of *soft landings* `K` in 10 draws is
`Binomial(10, q=0.0778)`. The original assertion required `K == 0`
(`fraction_fails == 1.0` exactly), which has probability
`p^10 = 0.9222^10 ~= 0.444`, i.e. the **original test failed on
~55.6% of runs** -- consistent with the reviewer's observed 40-55%
flake rate and with the sample failure it saw directly.

## Fix

Changed both assertions in
`tests/chapters/ch11/test_agent_evaluator.py` from exact equality to a
threshold:

```python
N_EVALS = 10
MIN_FAIL_FRACTION = 0.6

assert evaluator.fraction_fails(N_EVALS) >= MIN_FAIL_FRACTION
```

Threshold choice (not picked arbitrarily -- computed against the true
distribution, per the fixer's instructions to avoid "barely enough to
pass once"): with `p ~= 0.9222`, `N_EVALS = 10`, the test's own
false-failure rate (probability the *correct* production code still
produces `fraction_fails < threshold` on an unlucky draw) is the
binomial upper tail `P(K > 4)` where `K ~ Binomial(10, q=0.0778)`:

| threshold (`fraction_fails >=`) | allowed soft landings | test's own false-failure rate |
|---|---|---|
| 0.8 (reviewer's example) | <= 2 of 10 | ~3.7% |
| 0.7 | <= 3 of 10 | ~0.52% |
| **0.6 (chosen)** | **<= 4 of 10** | **~0.051% (~1 in 1950 runs)** |
| 0.5 | <= 5 of 10 | ~0.0035% |

`0.6` was chosen as the smallest change that pushes the false-failure
rate to a negligible level (~1 in ~2000 runs, vs. the original ~1 in 2
runs) while still asserting something meaningful and non-trivial: "an
untrained/random free-falling agent fails at least 60% of the time" is
a substantive claim (true rate is ~92%), clearly distinguishing a
working agent/physics/environment wiring from a broken one (e.g. a bug
that made every landing soft, or that made the agent apply upward
thrust, would trip this assertion), without chasing an unrealistic
"never observed to fail even once in thousands of CI runs" bar that
`0.8` (or higher) would require without also increasing `N_EVALS` well
beyond 10 (a larger, more invasive change than necessary here).

Also corrected the module docstring's claim that the lander "ALWAYS
crashes... fraction == 1.0, not merely high" (lines 10-17 originally),
which was the same incorrect assumption that produced the flaky
assertions, and renamed
`test_fraction_fails_is_one_for_an_untrained_zero_weight_agent` to
`test_fraction_fails_is_mostly_one_for_an_untrained_zero_weight_agent`
to match its corrected behavior.

No production code was changed -- `EnvironmentLunar`, `AgentLunar`,
`StartStateSupplierRandomHeightZeroSpeed`, and `AgentEvaluator` all
faithfully implement the physics/agent/evaluation logic; the bug was
purely a wrong probabilistic assumption baked into the test.

`tests/chapters/ch11/test_episode_creator.py`'s
`test_untrained_agent_episode_always_ends_in_failure` (Java-ported, uses
`creator.create()` with exploring/sampled actions rather than
`fraction_fails`'s deterministic mean action, over a single episode) was
**not** touched -- it is a different test, not part of the reviewer's
Finding 1, and out of scope for this targeted fix.

## Test result after fix

Ran `python -m pytest tests/chapters/ch11 tests/core -q` **three times in
a row**:

* Run 1: `359 passed, 1 warning in 6.27s` (warning is a pre-existing,
  unrelated `matplotlib` "more than 20 figures open" `RuntimeWarning`
  from `heat_maps_agent_plotter.py`, not a test failure)
* Run 2: `359 passed, 1 warning in 6.26s`
* Run 3: `359 passed, 1 warning in 6.33s`

Also ran a **20,000-iteration Monte Carlo stress test** driving the
*actual* fixed test's logic (fresh `AgentEvaluator`/dependencies each
iteration, `fraction_fails(10) >= 0.6`) directly against the production
`fraction_fails` implementation to empirically estimate the fix's real
false-failure rate at scale (impractical to reach via repeated `pytest`
invocations alone): **16 false failures out of 20,000 simulated runs
(0.080%, ~1 in 1250)**. This is the same order of magnitude as the
~0.051% (~1 in 1950) analytic binomial prediction -- the small gap is
expected Monte Carlo sampling noise around a rare event, not a sign the
threshold is wrong. Either way, this is a ~700-1200x reduction in flake
rate versus the original assertion's observed ~55% failure rate, and
low enough that it did not appear at all across the 3 `pytest` runs
below or the earlier direct 4-test run.

## Outcome

Chapter 11's previously flaky `test_agent_evaluator.py` assertions are
fixed. `359 passed, 0 failed` reproduced across all runs; the fix is
statistically robust (estimated false-failure rate ~1 in ~2000 runs,
down from ~1 in 2), and the docstring/test name now accurately describe
the agent's true (not literally 100%) fail rate.
