# Chapter 13 Review (python-reviewer)

Java is read-only; nothing under `C:/JavaCode/relexp-java` was modified.

## Overall status

**PASS** (was PASS WITH ISSUES at initial review; Finding 1 below was
applied immediately after review as a trivial one-line fix, see
"Post-review fix" at the end of this document).

The MCTS engine and both scenarios (jumper, lane_change) are a faithful,
runnable, understandable port of the Java reference. Every core
algorithmic detail I checked line-by-line against Java -- UCT selection
formula and its `parent_count > 0` precondition, the untried-action
expansion, the rollout/simulation depth accounting (continuous with tree
depth, not restarted at 0), the two-regime (normal/defensive)
backpropagation and its `is_any_fail()` trigger, and above all the
absolute-position- vs. position-relative-discounting distinction between
`Path.returns()` and `Path.return_for_pos_in_path()` -- matches the Java
source exactly, including non-obvious quirks (e.g. `Tree.number_of_nodes()`'s
undercounting recursion, reproduced verbatim and correctly). No
correctness bugs found in the algorithm itself. The issues below are
narrower: a runner default that undersells the lane_change demo, and a
few smaller polish items.

## Test status

Ran the exact command from the role instructions:

```
cd C:/PythonCode/relexp-python
MPLBACKEND=Agg python -m pytest tests/chapters/ch13 tests/core/learningutils tests/core/util -q
```

Result: **101 passed, 0 failed** (independently re-run, not just trusted
from the fix log). This matches the fixer's last reported count.

I also spot-checked robustness of the two workload-sensitive tests beyond
trusting the single run:
* `test_searcher_lane.py` (`MAX_ITERATIONS = 8_000`) -- passed on this
  run; the fix-log documents 40/40 passes across two batches, and the
  reasoning (UCT can converge on a locally-explored failing branch at low
  iteration counts, needs enough iterations to escape it) is sound and
  verified by direct experimentation below.
* `test_optimal_path_extractor.py` -- passed; the fixer's `root.update(...)`
  fixture fix is a correct, non-weakening precondition fix, confirmed by
  reading `Selector._value_uct`'s `parent_count <= 0` guard, a faithful
  port of Java's `Preconditions.checkArgument(parentCount > 0, ...)`.

## Runner status

All 3 non-animation runners under `run/ch13/` were smoke-run directly
(not just via pytest), matching each relevant Java runner under
`C:/JavaCode/relexp-java/src/run/java/ch13`:

* `runner_searcher_jumper.py` (Java: `RunnerSearcherJumper.java`) -- ran
  with its default 100 iterations (matches Java's shipped `HUNDRED`
  preset). Produced a 13-node tree, 3-node optimal path ending at
  `StateJumper(height=3, x_pos=3)` -- i.e. the search successfully climbs
  to `max_height`, exactly the behavior `TestSearcherJumper` (and its
  Python port) assert. Writes `pictures/ch13/climb_mcts_100iter.dot` and
  prints the `dot -Tpng ...` command, matching Java's console/file output.
* `runner_dot_file_generator.py` (Java: `RunnerDotFileGenerator.java`) --
  ran with no search, produced well-formed `digraph MCTS {...}` text from
  the hand-built `tiny_tree` fixture with the hard-coded best-path index,
  exactly mirroring Java.
* `runner_searcher_lane.py` (Java: `RunnerSearcherLane.java`) -- ran at a
  reduced 1,500 iterations for the smoke check (not the full 50,000), and
  separately timed a full 50,000-iteration run to evaluate the runner's
  own default (see Finding 1): **50,000 iterations completed in ~4.1
  seconds** and produced a well-converged optimal path (final `y =
  -3.14`, within tolerance of the `-3.0` target), a 1,051-node tree, and
  both matplotlib figures. Confirms the full search -> extract -> dot ->
  plot pipeline is wired correctly end-to-end and is fast enough to run
  at Java-parity iteration counts routinely.

`RunnerSearcherLaneAnimation` is correctly and intentionally not ported,
per `CLAUDE.md` and the established chapters 4/6/10/11/12 precedent.

## Plotting status

* `DotFileGenerator` (`src/chapters/ch13/plotting/dot_file_generator.py`
  vs. `DotFileGenerator.java`) -- same DOT-format semantics: one node per
  tree `Node` labeled `(name|action)\n<count|value>` (root: `(name)\n<...>`),
  best-path edges thick (`penwidth=3`) vs. all others thin (`penwidth=1`),
  depth cutoff for large trees. Verified by direct execution (see Runner
  status) that generated text is well-formed and matches this format.
* `runner_searcher_lane.py`'s two matplotlib figures reproduce Java's two
  XChart figures with the same meaning: angles chart (steer + heading vs.
  synthetic "Time (ms)" x-axis, y-label "Angle (Deg)", legend with
  "steer"/"heading" series) and position chart (y vs. same x-axis,
  y-label "Position (m)"). Verified both axis labels and series labels
  directly (also covered by `test_runner_smoke.py`). No plots are omitted
  relative to Java, and no extra ad hoc plots were invented.
* `runner_searcher_jumper.py` correctly has no matplotlib output, matching
  Java (that scenario is dot-file + console only).

## Findings

Ordered by priority (severity x ease of fix).

1. **[Medium severity, trivial fix] `runner_searcher_lane.py`'s shipped
   default (`max_iterations=1000`) undersells the lane_change demo and
   can silently produce a failing example.** Java's `RunnerSearcherLane`
   always runs the full 50,000-iteration `test()` settings; the Python
   port's `main()` defaults to 1,000 (inherited from the
   python-test-writer's smoke-test-oriented assumed signature, never
   revisited for the *shipped* interactive default). I measured this
   concretely: at 1,500 iterations the optimal path ends at a **failing**
   off-road state (`y = 0.35`, the exact fail state also seen in the test
   suite's earlier flakiness at 3,000 iterations); at the full 50,000
   iterations it converges nicely (`y = -3.14`, near the `-3.0` target)
   in only **~4.1 seconds**. Since the full Java-parity workload is fast
   in Python, there is no real performance reason for the low default --
   running `python -m run.ch13.runner_searcher_lane` as the module's own
   docstring instructs will, more often than not, produce a
   pedagogically weak (or outright failing-path) result instead of the
   converged demo Java always shows. Recommended fix: change `main()`'s
   default to `max_iterations=50_000` (or another value verified to
   converge reliably), keeping the parameter so tests/smoke-checks can
   still override it down.

2. **[Low severity, trivial fix] `runner_searcher_lane.py`'s docstring
   doesn't mention the reduced default at all.** Even independent of
   Finding 1, the module docstring should note if/why the shipped default
   iteration count differs from Java's 50,000, the way
   `test_searcher_lane.py`'s docstring carefully documents its own
   reduced-iteration deviation and flakiness history. Currently a reader
   diffing this runner against Java has no signal that the default was
   ever changed.

3. **[Low severity, no fix needed -- informational] Java's own
   `RunnerSearcherJumper` tie-break preset naming
   (`HIGHEXP_NOTDEFBACKUP`) is slightly misleading** (it does not disable
   the defensive-backup code path, only makes its numbers equal to the
   normal regime) and this is preserved as-is in
   `DEFAULT_RUNNER_SETTINGS` in `runner_searcher_jumper.py`. This is
   correct fidelity to Java, not a bug -- flagging only so a future
   reader isn't confused, no action needed.

4. **[Very low severity, trivial] Minor magic-number duplication**:
   `TINY = 0.01` is defined identically in both
   `environment_lane.py` and (implicitly, via `y_pos_desired_margin`, a
   different constant) `lane_change_parameters.py` -- not a bug (this
   mirrors Java's own private `TINY` field on `EnvironmentLane`), just
   worth noting there is no shared core constant for it. No action
   needed; Java has the same duplication.

No other correctness, structural, or dependency issues were found:
imports are clean (no accidental dependency on chapters 2-12, no
circular imports -- verified by importing `searcher.py` and all 3 runners
directly), no duplicated core functionality (both new core additions,
`src/core/learningutils/reward_list_utils.py` and
`math_util.is_equal_doubles`, are used from `src/core`, never
re-implemented locally), no dead code beyond the same dead constants Java
itself has (and which the conversion notes correctly chose to drop), and
the `Node`/`NodeInfo`/`Family` and `Path`/`PathInfo` and `Tree`/`TreeInfo`
collapses are complete -- every Java `.info().xxx()` accessor has a
plain-method equivalent, nothing was silently dropped.

## Final recommendation

Chapter 13 is ready to use as the Python equivalent of the Java book
code. The algorithm, both scenarios, all three non-animation runners, and
both plots are faithful and correct. The one real actionable item
(Finding 1) is a one-line default-value change to `runner_searcher_lane.py`
that would make the shipped runnable example reliably match Java's
canonical, well-converged demonstration instead of occasionally showing a
failed/off-road path -- worth fixing before calling the chapter fully
polished, but it does not block using the chapter as-is (the search
engine, tests, and plotting are all correct; a caller can already pass
`max_iterations=50000` explicitly today).

## Post-review fix

Finding 1 was applied immediately after this review: `run/ch13/runner_searcher_lane.py`'s
`main()` default changed from `max_iterations=1000` to `max_iterations=50_000`
(Java-parity). Verified directly: the runner now converges to a
non-failing optimal path (`y = -3.138`, near the `-3.0` target) in ~4.3s.
Full regression suite re-run after the change:
`pytest tests/chapters/ch13 tests/core/learningutils tests/core/util -q`
-> **101 passed, 0 failed**. Finding 2 (docstring not mentioning a reduced
default) is now moot since the default matches Java's canonical value.
Findings 3 and 4 remain informational only, no action needed.
