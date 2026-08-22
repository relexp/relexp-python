# Chapter 13 Conversion Notes -- core-converter

Scope: only the two small core additions identified by `ch13-analysis.md`
section 4. No chapter code translated in this pass.

## Core files translated

* `src/core/learningutils/__init__.py` -- new empty package (new
  top-level core package, mirrors Java `core.learningutils`, distinct
  from the existing `core.learninggadgets` package).
* `src/core/learningutils/reward_list_utils.py` -- new module, ports the
  2 of 5 `MyRewardListUtils` methods actually used by chapter 13:
  * `discounted_elements(rewards, discount) -> list[float]` --
    element-wise `rewards[i] * discount**i`, 0-indexed from position 0 of
    whatever sequence is passed in.
  * `get_returns(discounted_rewards) -> list[float]` -- reverse/suffix
    cumulative sum, `returns[i] = sum(discounted_rewards[i:])`.
  Implemented with a single reversed-accumulation loop then a final
  `.reverse()`, equivalent to but simpler than the Java
  build-then-`Collections.reverse()` pattern.

## Core files extended

* `src/core/util/math_util.py` -- added `is_equal_doubles(a, b, delta) ->
  bool` = `abs(a - b) < delta` (strict, matching Java
  `MathUtil.isEqualDoubles` exactly). Deliberately not `math.isclose`
  (different, relative-tolerance-by-default semantics).

## Existing core functionality reused (not re-added)

* `src/core/util/math_util.py::discounted_sum` already matches Java
  `MyRewardListUtils.discountedSum` -- not duplicated.
* Python's built-in `random` module -- no `RandUtil` port needed or
  added (matches established project pattern).

## Intentionally omitted (per analysis, not used by chapter 13)

* `MyRewardListUtils.discountedSum` (duplicate of `math_util.discounted_sum`).
* `MyRewardListUtils.cumulativeSum`.
* `MyRewardListUtils.discountedElementsReverse`.
* `MyRewardListUtils.getDiscountList` (private helper folded directly
  into `discounted_elements`'s list comprehension instead of ported as a
  separate function -- Python doesn't need the intermediate discount-list
  object Java builds via `elementProduct`/`dotProduct`).

## Python-specific decisions

* Kept `learningutils` as its own package (not folded into
  `learninggadgets` or `util`) to preserve the Java package-name
  correspondence, per the role instructions and `CLAUDE.md`.
* `discounted_elements`/`get_returns` are plain module-level functions
  (no wrapper class), matching the existing `math_util.py` style and
  Java's `MyRewardListUtils` being a static-method-only utility class
  with a private constructor (no Python equivalent needed).

## Test run

`python -m pytest tests/core/learningutils tests/core/util -q`
-> **35 passed**, 0 failed.

## Unresolved dependencies

None. Both core additions identified in `ch13-analysis.md` section 4 are
complete and pass their pre-written tests. No further core work is
required before `chapter-converter` proceeds with chapter 13's
domain/implem/factory code.

---

# Chapter 13 Conversion Notes -- chapter-converter

Scope: full chapter 13 translation (domain MCTS engine, jumper and
lane_change scenarios, factories, dot-file plotting, 3 non-animation
runners). Animation package/runner intentionally skipped per role
instructions and established precedent (chapters 4, 6, 10, 11, 12).

## Files translated

Domain (`src/chapters/ch13/domain/`):
* `environment/step_return.py`, `experience.py`, `environment_i.py`
* `tree/statistics.py`, `node.py` (folds Node/NodeInfo/Family into one
  class), `tree.py` (folds Tree/TreeInfo, including its exact
  node-counting/depth/min-max recursions)
* `searcher/searcher_parameters.py`, `outer_dependencies.py`, `path.py`
  (folds Path/PathInfo), `selector.py`, `expander.py`, `simulator.py`,
  `back_propagator.py`, `optimal_path_extractor.py`, `searcher.py` (no
  animation parameter -- see below)

Implem: `implem/jumper/action_jumper.py`, `state_jumper.py`,
`jumper_parameters.py`, `environment_jumper.py`; `implem/lane_change/
action_lane.py`, `state_lane.py`, `lane_change_parameters.py`,
`environment_lane.py`.

Factory: `factory/jumper/jumper_parameters_factory.py`,
`factory_searcher_parameters_jumper.py`, `factory_name_function_jumper.py`,
`factory_rollout_policy_jumper.py`, `factory_tree_jumper.py`,
`factory_dependencies_jumper.py`, `runner_settings.py`,
`factory_experience_list.py`; `factory/lane_change/
lane_change_parameters_factory.py`, `factory_searcher_settings_lane_change.py`,
`factory_name_function_lane_change.py`, `factory_rollout_policy_lane_change.py`,
`factory_tree_lane_change.py`, `factory_dependencies_lane_change.py`.

Plotting: `plotting/dot_file_generator.py`.

## Runners translated (`run/ch13/`)

* `runner_searcher_jumper.py` -- search + dot-file export + console tree
  dump; no matplotlib (matches Java, which has no chart output for this
  scenario).
* `runner_searcher_lane.py` -- search + depth-limited dot-file export +
  2 matplotlib figures (angles chart: steer/heading vs. a synthetic
  time-ms axis; position chart: y vs. the same axis), replacing Java's
  XChart output 1:1 in meaning.
* `runner_dot_file_generator.py` -- no search, exports the hand-built
  tiny_tree fixture with a hard-coded best path, exactly like Java.
* `RunnerSearcherLaneAnimation` intentionally NOT translated.

## Key correctness decisions (verified against ch13-analysis.md)

* `Path.returns(discount)` uses absolute-position discounting
  (discount**i indexed from the start of the combined tree+simulation
  reward list, then a suffix sum) -- NOT simplified to be
  position-relative. `return_for_pos_in_path(pos, discount)` is the
  separate, genuinely position-relative formula. Both verified against
  the hand-computed [4.5, 2.5, 1.0] test in test_path.py.
* Searcher.search() backpropagates unconditionally every iteration, even
  when expand/simulate were skipped (traversal alone reaching a terminal
  node).
* Two distinct depth caps preserved with their exact counters:
  max_tree_depth gates traversal/expansion (checked against
  path.length_nodes_tree()); max_depth gates simulation length (checked
  against a depth counter that starts at the path's existing tree length
  and increments once per simulated step).
* BackPropagator.update uses enumerate(path.nodes) to index directly
  into returns instead of Java's nodes.indexOf(node) -- a safe,
  meaning-preserving simplification flagged as such in the analysis.
* Node/NodeInfo/Family collapsed into one Node class; every Java
  node.info().xxx() accessor is a plain method on Node. Path/PathInfo
  and Tree/TreeInfo collapsed the same way.
* Node's equality/hash mirror Java exactly (name+experience for
  equality, hash(experience) alone for hashing) since Selector uses
  nodes as dict keys.
* jumper's ground-level special case (height==0 and x_pos>0 -> next
  state ignores the action, walks forward at height 0, NOT itself a
  fail) and the additive (not exclusive) coin/fail reward combination
  are both preserved exactly, verified against
  test_environment_jumper.py.
* lane_change's forward-Euler integration order preserved exactly
  (heading angle updated first using the freshly-computed
  heading_angle_dot, then position integrated using the NEW heading
  angle, same step) -- semi-implicit-style, matching Java line for line.
* lane_change's shipped rollout policy is zero_or_random (80% ZERO,
  wired into every factory/runner) -- not the unused uniform "random"
  policy, which was renamed uniform_random in Python to avoid shadowing
  the stdlib random module (flagged as a risk in both the analysis and
  test-notes).
* StateJumper/StateLane use full-field dataclass equality/hash,
  deliberately not replicating Java's partial-equality quirks (neither
  is relied on by any behavior in this chapter, per the analysis).
* FactoryExperienceList.experience_list_jumper_fail_end preserves a
  genuine Java fixture quirk verbatim: the second Experience's recorded
  action is UP even though N (DOWN) was the action actually stepped.
  This is test-support-only code; the mislabeled action has no effect on
  reward/state values, and the exact backprop values it produces
  (verified by hand: 3.0 for the non-fail case) match
  test_back_propagator.py's ground truth.

## Python-specific decisions

* Searcher.search(root) has no animation parameter at all (not even an
  internal no-op stand-in) -- per-iteration OptimalPathExtractor
  re-extraction and TreeInfo recomputation, which Java only does to feed
  the (out-of-scope) animation, are skipped entirely. This is a
  meaningful speedup, not just a simplification: it is what makes the
  lane_change end-to-end test's thousands of iterations tractable in
  pure Python.
* DotFileGenerator builds the .dot text via a list of lines joined once,
  rather than Java's mutable StringBuilder field -- same output
  semantics (node labels, thick/thin best-path edges, depth cutoff),
  simpler Python idiom.
* Tree.to_string() (a light port of Java's recursive Tree.toString())
  was added for the jumper runner's optional console dump; not
  exercised by any test, purely a parity nicety.

## Test run result

`python -m pytest tests/chapters/ch13 -q`: 63 passed, 3 failed (66
total), plus core tests (reward_list_utils, math_util) already passing
from the core-converter stage.

Failures, both pre-existing test-authoring issues rather than
implementation bugs:

1. test_optimal_path_extractor.py, all 3 tests -- fail with
   "ValueError: Parent count cannot be zero", raised by Selector's UCT
   precondition (parent_count > 0), which is a direct, intentional port
   of Java's Preconditions.checkArgument(parentCount > 0, ...). The test
   builds a tiny_tree() and updates the two children's statistics but
   never calls tree.root.update(...) first, unlike test_selector.py's
   otherwise-identical fixture (which explicitly updates the root "so
   parentCount > 0 for the UCT log term"). Since
   OptimalPathExtractor.extract calls select_greedy_from_tried_actions
   on the root, it hits the same precondition Java would hit in this
   exact scenario. This looks like a missing
   tree.root.update(1.0, 0) line in the new (no-Java-equivalent) test
   fixture, not a chapter-converter bug -- flagging for the fixer loop
   rather than modifying the test myself.
2. test_searcher_lane.py::test_search_finds_a_path_that_approaches_the_
   desired_y_position -- intermittent/flaky at the test-writer's chosen
   MAX_ITERATIONS = 3_000 (unseeded MCTS): passed on one run, failed on
   another with the optimal path's final y off by roughly 2.85 from the
   0.5 tolerance around y_pos_desired=-3.0. This is exactly the risk the
   test-writer flagged in ch13-test-notes.md section 2 as "if flaky,
   python-fixer should raise MAX_ITERATIONS" -- not something to fix by
   touching chapter code, since the underlying search/backprop/UCT
   implementation is a faithful port and the same 3,000-iteration budget
   will sometimes and sometimes not converge within tolerance for this
   stochastic algorithm.

## Unresolved / flagged for later stages

* test_searcher_lane.py's iteration count may need raising by
  python-fixer (see above) -- per both CLAUDE.md and the test's own
  docstring, the fix should be a documented iteration-count increase,
  not a loosened tolerance or weakened tree-size assertion.
* test_optimal_path_extractor.py's 3 failing tests likely need a
  tree.root.update(LEARNING_RATE, 0) (or equivalent) added to their
  fixture setup to match test_selector.py's pattern and Java's actual
  UCT precondition -- flagged rather than silently patched, since
  modifying tests is outside this role's scope.
