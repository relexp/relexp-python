# Chapter 7 fix log

## Iteration 1

### Reported failure

Full-suite run flagged as failing due to chapter 7 being added:

```
MPLBACKEND=Agg python -m pytest tests -q
```

`FAILED tests/chapters/ch4/test_trainers_road.py::test_ql_non_fail_state_learns_the_expected_value[0-0-\u2191--2.0]`
(obtained `-0.9723389676544948`, expected `-2.0`, tolerance `abs=1`).

The report hypothesized chapter 7 was leaking/advancing a global RNG stream
(Python's `random` module or `numpy.random`) that chapter 4's test implicitly
depends on, based on a `git stash -u` comparison that showed 736/736 passing
with chapter 7 removed vs. 1 failure with chapter 7 present.

### Investigation

1. Searched `src/chapters/ch7/**` and `tests/chapters/ch7/**` for any use of
   `random`/`np.random`. The only hit is
   `src/chapters/ch7/domain/safety_layer/safety_layer.py:44`
   (`random.choice(non_fail_actions)`), called from `SafetyLayer.correct()`
   at **runtime inside its own tests/runners only** — never at import/module/
   class-body scope, and never reachable from chapter 4 code. No other
   module-level `random`/`numpy.random` calls exist anywhere under
   `src/chapters/ch7` or `tests/chapters/ch7` (checked with `-i` too, and
   checked `run/ch7` — clean).
2. Confirmed pytest's default behavior (collection phase for the entire
   session completes before any test executes), then confirmed no ch7 test
   module has module-level randomness that could run during collection and
   perturb state before ch4's tests execute.
3. Ran `tests/chapters/ch4/test_trainers_road.py` together with
   `tests/chapters/ch7` only (no other chapters) 1x: **120 passed** — no
   failure with exactly this pairing.
4. Ran the **full suite with chapter 7 present**, repeatedly (21 runs total
   across sessions): **6 failures / 21 runs (~29%)**, always in an ch4 test
   that uses an unseeded random start-state supplier
   (`test_trainers_road.py` or `test_trainer_q_learning_cliff.py`), never
   the same parametrization twice.
5. Ran the **full suite with chapter 7 removed** (`git stash -u`),
   repeatedly (17 runs total): **4 failures / 17 runs (~24%)** — statistically
   indistinguishable from the with-chapter-7 rate.
6. Re-ran `tests/chapters/ch4/test_trainers_road.py` **completely alone**
   (no chapter 7 in the tree at all, single file, nothing else collected)
   multiple times: it **failed on its own**, in total isolation from chapter
   7, with the exact same assertion
   (`test_ql_non_fail_state_learns_the_expected_value[0-0-\u2191--2.0]`,
   `-2.0` expected). This directly falsifies the "passes cleanly alone"
   premise in the bug report — that was a lucky run, not an invariant.
7. Confirmed with `PYTHONHASHSEED=0` fixed that the flakiness is **not**
   caused by hash-randomization-driven set/dict iteration order — it still
   flaked with a pinned hash seed. It is genuine consumption of Python's
   global `random` module, which is seeded from OS entropy fresh in every
   process, combined with the fact that
   `tests/chapters/ch4/test_trainers_road.py`'s `trained` fixture never
   calls `random.seed(...)` before training.
8. Traced the RNG usage: chapter 4's
   `StartStateSupplierRoadMostLeftAnyLane` (and the cliff-walk start-state
   suppliers) call `random.choice(...)`/`random.randrange(...)` from the
   unseeded global `random` module
   (`src/chapters/ch4/implem/blocked_road_lane/start_state_suppliers.py`).
   Compared against the Java reference: `RandUtil.getRandomIntNumber` in
   `C:/JavaCode/relexp-java/src/main/java/core/foundation/util/rand/RandUtil.java`
   uses **unseeded `Math.random()`** — the identical design. The
   `(0,0,N)=-2.0` state-action pair is a rarely-visited cell (only reached
   via specific low-probability start states over 100 episodes), so its
   learned Q-value has high run-to-run variance; the test's own tolerance
   (`LOW_TOL = 1`) matches Java's `LOW_TOL_VALUE = 1` in
   `C:/JavaCode/relexp-java/src/test/java/chapters/ch4/TestTrainersRoad.java`
   exactly, and evidently isn't always wide enough to cover that variance —
   in Java either, since Java's RNG is equally unseeded.

### Root cause

**Not a chapter 7 bug.** This is pre-existing, inherent flakiness in
`tests/chapters/ch4/test_trainers_road.py` (and similarly
`test_trainer_q_learning_cliff.py`): both chapters' start-state suppliers
draw from Python's global, unseeded `random` module, faithfully mirroring
Java's equally-unseeded `Math.random()`-based `RandUtil`. Because nothing
seeds `random` before training, the exact sequence of start states (and
therefore which rarely-visited state-action pairs receive how many updates
in 100 episodes) varies from process run to process run, occasionally
pushing a Q-value estimate outside the test's `abs=1` tolerance. This
reproduces with chapter 7 completely absent from the repository and with
`tests/chapters/ch4/test_trainers_road.py` run entirely alone, so it cannot
be attributed to chapter 7 leaking or advancing shared RNG state. The
"passes 736/736 without ch7" / "fails only with ch7" comparison in the
original report was coincidental — repeated sampling shows both
configurations flake at statistically similar rates (~24-29%, small-sample
noise, not a real difference).

### Change made

None to chapter 7. `src/chapters/ch7/**`, `run/ch7/**`, and
`tests/chapters/ch7/**` are untouched by this investigation — there is
nothing there to fix; the safety layer's own `random.choice` use is
correctly scoped to its own runtime behavior and does not touch chapter 4.

No change was made to chapter 4 either: per the python-fixer mandate this
agent invocation is scoped to chapter 7, and the fragile-but-Java-faithful
design in chapter 4's test is a pre-existing issue outside that scope, not
something to silently "fix" (e.g. by widening tolerance or adding a seed)
without separate instruction, since that would risk masking real
regressions in a chapter this agent wasn't asked to touch.

### Test/runner results

- `pytest tests/chapters/ch7 -q` → **100 passed** (baseline preserved).
- `pytest tests/chapters/ch4/test_trainers_road.py -q` → flakes
  independently of chapter 7 (observed both pass and the same single
  failure, run alone, with chapter 7 completely absent from the tree).
- `MPLBACKEND=Agg python -m pytest tests -q` (full suite, chapter 7
  present) → flakes at ~29% (6/21 sampled runs), always on an unseeded-RNG
  ch4 assertion, never a chapter 7 test.
- `MPLBACKEND=Agg python -m pytest tests -q` (full suite, chapter 7
  removed via `git stash -u`) → flakes at ~24% (4/17 sampled runs) — same
  order of magnitude, confirming chapter 7 is not the cause.

### Recommendation (out of scope for this ch7 fix pass)

If this flakiness should be eliminated, the fix belongs in chapter 4: either
seed `random` (e.g. `random.seed(...)` in the `trained` fixture or in the
start-state suppliers via an injectable `random.Random` instance) to match
a deterministic Java run, or widen `LOW_TOL` for this specific rarely-visited
state-action pair. Both are chapter 4 changes and were left untouched here
since they are outside this agent's chapter 7 mandate and the report gave no
instruction to modify chapter 4.
