# Chapter 13 Fix Log

Role: python-fixer. Java is read-only and was not modified.

## Iteration 1: `test_optimal_path_extractor.py` -- `ValueError: Parent count cannot be zero`

**Failure**

```
tests/chapters/ch13/test_optimal_path_extractor.py::test_extract_stops_at_a_leaf_and_picks_the_higher_value_child
tests/chapters/ch13/test_optimal_path_extractor.py::test_extract_prefers_the_other_child_when_it_has_the_higher_value
tests/chapters/ch13/test_optimal_path_extractor.py::test_extract_continues_through_a_fully_expanded_non_terminal_node
```
all failing with `ValueError: Parent count cannot be zero` raised from
`src/chapters/ch13/domain/searcher/selector.py::Selector._value_uct`.

**Diagnosis**

Read `src/chapters/ch13/domain/searcher/selector.py` and
`src/chapters/ch13/domain/searcher/optimal_path_extractor.py`, and their
Java originals (`C:/JavaCode/relexp-java/src/main/java/chapters/ch13/domain/searcher/workers/Selector.java`,
`.../searcher/path/OptimalPathExtractor.java`).

`Selector._value_uct` raises `ValueError("Parent count cannot be zero")`
whenever `parent.count() <= 0`. This is a **faithful, intentional port**
of Java's own precondition:

```java
Preconditions.checkArgument(parentCount > 0, "Parent count cannot be zero");
```

in `Selector.valueUct`. `OptimalPathExtractor.extract(root)` calls
`selectGreedyFromTriedActions(currentNode)` starting at `root`, so `root`
must have a nonzero visit count (`root.update(...)` called at least once)
before extraction begins. Java's own `TestSelector` fixture works around
this exact requirement by calling `tree.getRoot().update(1.0, 0)` before
any selection call -- and the Python port's `tests/chapters/ch13/test_selector.py`
correctly replicates this (`tree.root.update(LEARNING_RATE, 0)` in its
`tree_and_selector` fixture).

The three new `test_optimal_path_extractor.py` fixtures (Python-only,
no Java equivalent -- see `ch13-analysis.md` section 7) built a tree and
set child/grandchild values via `.update(...)`, but never called
`tree.root.update(...)` first. **Root cause: missing test-setup line,
not a production bug.** `Selector`'s precondition is correct and must not
be relaxed -- an MCTS node with zero visits legitimately cannot compute
`log(parent_count)` for the UCT exploration term, and relaxing the guard
would silently hide a real "selecting from an unvisited node" bug
elsewhere.

**Change** (test-only, not production code)

Added `tree.root.update(LEARNING_RATE, 0)` as the first statement in each
of the three test bodies in
`tests/chapters/ch13/test_optimal_path_extractor.py`, exactly matching the
established pattern in `test_selector.py`. This is not a weakened
assertion -- it only satisfies a real precondition the algorithm requires
before it can be exercised at all, with no change to any of the three
tests' actual assertions.

While fixing this, running `test_extract_continues_through_a_fully_expanded_non_terminal_node`
surfaced a *second*, related fixture bug (same root cause pattern, just
one level deeper): the test fully expands `child0` with two grandchildren
(`gc-UP`, `gc-N`) but only ever calls `.update(...)` on `gc-UP`
(`best_grandchild`), leaving `gc-N` at its initial `count=0`. Per
`Selector._value_uct` (and Java's `valueUct`), an unvisited child
(`child_count == 0`) scores `+inf` **unconditionally**, regardless of the
`uct_exploration` coefficient -- so this branch fires even under
`select_greedy_from_tried_actions` (which only zeroes the exploration
*coefficient*, not this branch):

```python
if child_count == 0:
    return math.inf
```

This meant `gc-N` (never updated) always outscored `gc-UP` (value 9.0,
count 1) regardless of `gc-UP`'s value, so the test's assertion that
extraction picks `best_grandchild` was failing for a different reason
than the missing-root-update issue. This is again a test-fixture gap, not
a production bug -- it is exactly Java's own designed behavior (an
MCTS node with a still-untried/never-backed-up child should always be
preferred, encoding "explore what we haven't measured yet" even during
greedy best-path extraction). Fixed by giving `gc-N` (`other_grandchild`)
one `.update(LEARNING_RATE, 0.0)` call so both grandchildren have
`count > 0` and the test cleanly exercises "greedy selection prefers the
higher-value visited child," which is what the test's docstring actually
intends to check.

**Result**

```
tests/chapters/ch13/test_optimal_path_extractor.py -- 3 passed
```

## Iteration 2: `test_searcher_lane.py` flakiness at `MAX_ITERATIONS = 3_000`

**Failure / investigation**

Per instructions, ran `tests/chapters/ch13/test_searcher_lane.py` 20 times
(more thorough than the requested 5, since the single-run cost is ~0.15s)
at its original `MAX_ITERATIONS = 3_000`:

```
PASS=16 FAIL=4   (20% failure rate)
```

Every failure showed the same signature: the optimal path's final node
was a **failing, terminal** state at `y=0.3498568731007512` (off the
target lane), e.g.:

```
assert 3.349856873100751 <= 0.5
  where state = ... isTerm{True}, isFail{True} ...
```

i.e. at 3,000 iterations, UCT sometimes converges on (and never escapes)
a locally-explored-enough but *failing* branch instead of continuing
search toward the target `y_pos_desired = -3.0`. This is a genuine
search-convergence problem (insufficient iterations for this stochastic
MCTS to reliably escape a bad early branch), not a wrong assertion or
wrong tolerance -- confirmed by inspecting the failing state itself
(`isFail=True`), which is exactly the failure mode the analysis doc
already flagged as a risk ("If this proves flaky ... python-fixer should
raise `MAX_ITERATIONS` ... rather than loosen the 0.5 tolerance").

**Change**

Raised `MAX_ITERATIONS` from `3_000` to `8_000` in
`tests/chapters/ch13/test_searcher_lane.py` (both the constant and its
docstring, which documents the flakiness history and why the fix is more
iterations, not a looser tolerance). No change to `Y_TOLERANCE` (0.5) or
the `size_tree > 5` assertion -- both come directly from the Java
reference test.

**Verification**

Ran the test 40 times total at `MAX_ITERATIONS = 8_000` (two batches of
20, to build real confidence beyond the requested 5x):

```
Batch 1: PASS=20 FAIL=0
Batch 2: PASS=20 FAIL=0
```

40/40 passed, ~0.15-0.25s per run (still fast for a unit test; roughly
1/6th of Java's 50,000-iteration reference count, up from the prior
1/17th).

## Final full-suite run

```
cd C:/PythonCode/relexp-python
MPLBACKEND=Agg python -m pytest tests/chapters/ch13 tests/core/learningutils tests/core/util -q
```

```
101 passed in 1.65s
```
