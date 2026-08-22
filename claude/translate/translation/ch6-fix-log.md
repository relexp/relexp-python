# Chapter 6 Fix Log

## Iteration 1

**Failure**

`tests/chapters/ch6/test_trainer_state_predictor.py::test_horizon_3_predicts_closer_to_the_true_value_than_horizon_1`

```
    trainer_hor1.train()
    trainer_hor3.train()
    ...
    assert error_hor3 < error_hor1
E   assert 5.218048215738236e-15 < 3.4416913763379853e-15
```

Both errors were ~1e-15 (pure floating-point noise around an already-converged
value of 1.0) instead of a clear, tolerance-scale separation.

**Root cause classification**: incorrect translated test (test-authoring bug,
not a production-code bug).

**Investigation**

* Java reference: `C:\JavaCode\relexp-java\src\test\java\chapters\ch6\TestTrainerStatePredictor.java`.
  Uses JUnit `@BeforeEach void init()`, which constructs brand-new
  `trainerHor1`/`trainerHor3` objects (untrained) before **every** `@Test`
  method runs. Each `@Test` method then calls `.train()` explicitly on its
  own freshly-constructed pair:
  * `whenPredicted_thenCorrect()` trains `trainerHor1` once (on a fresh object).
  * `whenHor3_thenBetterPred()` trains `trainerHor1` once and `trainerHor3`
    once (also on fresh objects, thanks to `@BeforeEach` rerunning first).
  So in Java, every `@Test` method always sees each trainer instance trained
  **exactly once**, regardless of test execution order.
* Python translation (`tests/chapters/ch6/test_trainer_state_predictor.py`,
  pre-fix lines 64-71) used
  `@pytest.fixture(scope="module")` for `trainer_hor1`/`trainer_hor3`. Module
  scope means pytest builds each fixture **once** and reuses the *same*
  object across all four test functions in the file, but the test bodies
  still contain the literal-translated `trainer_hor1.train()` /
  `trainer_hor3.train()` calls copied from the Java `@Test` bodies.
  * `test_horizon_1_predicts_state_values_close_to_the_true_goal_value` runs
    first (module/definition order) and calls `trainer_hor1.train()` once.
  * `test_horizon_3_predicts_closer_to_the_true_value_than_horizon_1` runs
    next and calls `trainer_hor1.train()` **again** (on the same,
    already-trained module-scoped object) plus `trainer_hor3.train()` once
    (its first and only training call).
  * Net effect: by the time the horizon-1-vs-horizon-3 comparison runs,
    `trainer_hor1` has been trained **twice** (2000 episodes' worth of
    updates) while `trainer_hor3` has been trained **once** (1000 episodes).
    Both agents had already converged to floating-point-exact 1.0 well before
    the first 1000 episodes finished (per `ch6-analysis.md` section 7's TOL=0.3
    budget), so the "extra" training on `trainer_hor1` doesn't push it away
    from 1.0 in any RL-meaningful sense -- it just perturbs the last few bits
    via additional near-zero learning-rate updates, leaving both errors at
    float-epsilon scale in an order that isn't reliably `error_hor3 <
    error_hor1`.
* Confirmed no other test in the file rescues this: the four tests run in
  file-definition order under pytest by default, so
  `test_horizon_1_predicts_state_values_close_to_the_true_goal_value`
  reliably runs (and trains `trainer_hor1`) before the comparison test.

**Conclusion**: `TrainerStatePredictor` production code is correct (verified
by cross-referencing `src/chapters/ch6/domain/trainers/state_predictor.py`
against
`C:\JavaCode\relexp-java\src\main\java\chapters\ch6\domain\trainers\state_predictor\TrainerStatePredictor.java`;
no discrepancy found). The bug is purely in the test file's fixture scope,
which does not reproduce JUnit's `@BeforeEach`-per-test-method semantics.

**Change**

`tests/chapters/ch6/test_trainer_state_predictor.py`: changed

```python
@pytest.fixture(scope="module")
def trainer_hor1():
    return _defined_trainer(1)


@pytest.fixture(scope="module")
def trainer_hor3():
    return _defined_trainer(3)
```

to

```python
@pytest.fixture
def trainer_hor1():
    return _defined_trainer(1)


@pytest.fixture
def trainer_hor3():
    return _defined_trainer(3)
```

(i.e. removed `scope="module"`, falling back to pytest's default function
scope). This makes each test function receive a freshly-constructed,
untrained trainer -- exactly mirroring Java's `@BeforeEach` reconstructing
`trainerHor1`/`trainerHor3` before every `@Test`. Each test's own explicit
`.train()` call (already present, copied faithfully from the Java `@Test`
bodies) then trains that fresh object exactly once, matching Java's observed
behavior. No production code was changed.

**Test result**

```
python -m pytest tests/chapters/ch6/test_trainer_state_predictor.py -v
4 passed
```

## Audit of the other 16 ch6 test files for the same bug class

Searched all `tests/chapters/ch6/*.py` for `scope="module"` fixtures. Found
three more, all trainer fixtures:

* `test_trainer_state_action_control_after_episode_treasure.py`
  (`trained_trainer`)
* `test_trainer_state_action_control_during_episode_splitting.py`
  (`trainer_hor1`, `trainer_hor3`)
* `test_trainer_state_action_control_after_episode_splitting.py`
  (`trained_trainer`)

For each, checked whether `.train()` is called inside the fixture itself
(once, at construction time) or repeated inside test bodies (the pattern
that caused the bug above):

* All three call `trainer.train()` **exactly once, inside the fixture
  function**, and no test body in any of these files calls `.train()` again.
  There is therefore no possibility of the asymmetric
  double-vs-single-training corruption found in
  `test_trainer_state_predictor.py` -- module-scope reuse here just means
  "train once, then run several read-only assertions against the same
  converged agent," which cannot desynchronize two trainers relative to each
  other.
* Cross-checked against Java where a reference exists:
  * `TestTrainerStateActionControlDuringEpisodeSplitting.java` also uses
    `@BeforeEach`, but its `init()` calls `trainerHor1.train()` and
    `trainerHor3.train()` **inside `init()` itself** (not in the `@Test`
    bodies) -- i.e. Java retrains fresh instances before every single test
    method, but always exactly once per instance per test method, with no
    test body calling `.train()` again. The Python module-scoped version
    trains once and reuses that one trained pair across all five test
    functions instead of retraining before each one. This differs from Java
    in *how many times* training happens (1 vs. 5 independent training runs)
    but not in *how many times each object is trained before being read*
    (always exactly once) -- so it cannot produce the specific
    double-training corruption this iteration fixed. All assertions in this
    file are tolerance-based (`pytest.approx(..., abs=TOL)` or `<` on
    already widely-separated values), not dependent on cross-test
    independence, so this is a legitimate (and cheaper) equivalent rather
    than a translation bug. Left unchanged.
  * `TestTrainerStateActionControlAfterEpisodeTreasure.java` is entirely
    `@Disabled` (including its `@BeforeEach`), per its class-level TODO "not
    using multi step for treasure," and its `test_trainer_state_action_control_after_episode_treasure.py`
    counterpart is a from-scratch Python smoke test with no Java behavior to
    match (documented in its own module docstring). Module-scope
    train-once-and-read is an intentional, reasonable choice for a smoke
    test. Left unchanged.
  * `test_trainer_state_action_control_after_episode_splitting.py` has no
    Java test counterpart at all (documented in its module docstring as a
    new test added to close a real coverage gap). Same train-once-in-fixture
    pattern, same reasoning. Left unchanged.

**Conclusion**: only `test_trainer_state_predictor.py` had the confirmed bug
class (module-scoped shared trainer + redundant explicit `.train()` call
repeated in a later test body). The other three `scope="module"` fixtures
train their trainer exactly once inside the fixture and are never
re-trained, so they do not exhibit this bug and were left unmodified.

## Final verification

```
python -m pytest tests/chapters/ch6 -v
117 passed, 1 skipped
```

```
python -m pytest tests/core tests/chapters -q
736 passed, 1 skipped
```

No regressions. No production code was modified in this fix.
