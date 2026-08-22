# Chapter 13 Test Notes (python-test-writer)

Tests only. No production code (`src/`, `run/`) was created or modified.
Every new test file below is expected to fail/error on collection until
`core-converter` and `chapter-converter` have run -- that is expected and
correct for this stage of the pipeline.

## 1. The single most important test in this chapter

`tests/chapters/ch13/test_path.py::test_returns_uses_absolute_position_discounting_not_position_relative`.

`PathInfo.returns(discount)` (what `BackPropagator` actually uses to
update every tree node's value) discounts each reward by `discount ** i`
using the ABSOLUTE index `i` within the combined tree+simulation reward
list, then takes a reverse/suffix cumulative sum. `returnForPosInPath(pos,
discount)` is a genuinely different, correctly POSITION-RELATIVE
computation. At `discount == 1.0` (every shipped "normal" backup regime)
the two are numerically indistinguishable, which is exactly why no
existing Java test at a non-1.0 discount catches a "simplification" of
`returns()` into the more intuitive position-relative formula.

The new test hand-builds a 3-node path with rewards `[2.0, 3.0, 4.0]`
(pure dummy states/actions, independent of jumper/lane_change) and, at
`discount=0.5`, asserts by hand computation:

* `returns(0.5) == [4.5, 2.5, 1.0]`
* `return_for_pos_in_path(0, 0.5) == 4.5` (agrees with `returns()[0]`,
  as it always must)
* `return_for_pos_in_path(1, 0.5) == 5.0` **!=** `returns()[1] == 2.5`
* `return_for_pos_in_path(2, 0.5) == 4.0` **!=** `returns()[2] == 1.0`
* the exact relation `returns()[i] == discount**i *
  return_for_pos_in_path(i, discount)` for every `i`
* a companion test confirms the two formulas DO coincide at
  `discount=1.0` (explaining why this needed a dedicated non-1.0 test)
* a third test confirms `returns(discount)` is exactly
  `get_returns(discounted_elements(rewards, discount))` from the new
  `src.core.learningutils.reward_list_utils` module

A python-fixer (or a careless chapter-converter) that "simplifies"
`returns()` to be position-relative MUST fail this test.

## 2. `TestSearcherLane`'s 50,000-iteration workload -- reduced for the Python test

`tests/chapters/ch13/test_searcher_lane.py` uses **`MAX_ITERATIONS =
3_000`** instead of Java's 50,000 (roughly 1/17th), obtained by taking
`factory_searcher_settings_lane_change.test()`'s settings and overriding
only `max_iterations` via `dataclasses.replace`. The same behavioral
assertions Java checks are preserved exactly: tree size > 5, and the
optimal path's final node has `y` within 0.5 of the target
`y_pos_desired = -3.0`.

3,000 was chosen as a starting judgment call (I could not run the test to
verify convergence empirically, since no production code exists yet) to
balance test runtime against giving UCT enough iterations to reliably
converge on this bounded control task (`max_tree_depth=16`, 3
actions/node, and the 80%-favor-ZERO rollout policy that further
stabilizes convergence). **If this proves flaky, python-fixer should
raise `MAX_ITERATIONS` and document the new count in this file** rather
than loosen the 0.5 `y` tolerance or the `> 5` tree-size assertion -- both
come directly from the Java reference and must not be weakened to hide a
real convergence problem. `test_searcher_jumper.py`, by contrast, uses
Java's literal 100 iterations unchanged (small enough to run as-is).

## 3. Java tests translated

| Java test | Python file | Notes |
|---|---|---|
| `TestNode` | `test_node.py` | Node/NodeInfo/Family folded into one `Node` class per CLAUDE.md; + 1 new state-vs-next-state RL-correctness test |
| `TestTree` | `test_tree.py` | Tree/TreeInfo folded; the ground-truth `number_of_nodes()==3, depth()==2` assertion preserved exactly (do not "clean up" the counting recursion without re-checking this) + 4 new tests for `nodes_at_depth`/`min_value`/`max_value`/`number_of_nodes_max_any_depth` (animation-only in Java, hence untested there) |
| `TestPath` | `test_path.py` | `correctPath` ported 1:1 + the critical discount=0.5 test (section 1) + reset/init/is_any_fail/values_tree tests |
| `TestSelector` | `test_selector.py` | all 5 cases ported; tie-break tests use "either child acceptable" per Java's own non-deterministic tie-break, exactly as Java does; + 1 new test isolating greedy (exploration=0) selection from UCT's exploration bonus |
| `TestExpander` | `test_expander.py` | ported 1:1 |
| `TestSimulator` | `test_simulator.py` | both cases ported 1:1 |
| `TestBackPropagator` | `test_back_propagator.py` | all 3 cases ported 1:1 (including the exact `3.0` hand-computed ground-truth value) + 1 new test explicitly guarding that the defensive regime uses `(discount_defensive, learning_rate_defensive)` and not the normal pair |
| `TestEnvironmentJumper` | `test_environment_jumper.py` | all 4 cases ported 1:1 + 1 new post-transition-state RL-correctness test |
| `TestEnvironmentLane` | `test_environment_lane.py` | all 6 cases ported 1:1 |
| `TestSearcherJumper` | `test_searcher_jumper.py` | ported 1:1 (100 iterations, unchanged); dropped the `.dot`-file-writing side effect (not behaviorally load-bearing per ch13-analysis.md section 7) |
| `TestSearcherLane` | `test_searcher_lane.py` | reduced-iteration variant, see section 2 |

## 4. New tests added (no Java coverage existed)

* `tests/core/learningutils/test_reward_list_utils.py` -- the NEW core
  package (`core.learningutils` has never been touched by a prior
  chapter). Covers `discounted_elements`/`get_returns` against the Java
  docstrings' own worked examples, edge cases (empty list, discount=0,
  discount=1 identity), and the composed usage `PathInfo.returns()`
  actually needs.
* `tests/core/util/test_math_util.py` -- extended (file already existed
  from ch2) with `is_equal_doubles` tests: strict `<` (not `<=`) at the
  tolerance boundary, symmetry, negative values, and an explicit guard
  against accidentally swapping in `math.isclose`'s relative-tolerance
  default semantics.
* `tests/chapters/ch13/test_optimal_path_extractor.py` -- entirely new
  (ch13-analysis.md section 7: no Java test exercises this in isolation,
  only indirectly via the two `TestSearcher*` end-to-end tests). Covers:
  stopping at a leaf and picking the higher-value child either way, and
  continuing greedily through a fully-expanded non-terminal node into its
  grandchildren.
* `tests/chapters/ch13/test_dot_file_generator.py` -- entirely new (no
  Java test asserts on `.dot` text content at all). Covers: well-formed
  digraph text containing every node name, best-path edges rendered thick
  (`penwidth=3`) vs. all-others thin, no thick edges when no best path is
  supplied, `max_depth` cutoff excluding deeper nodes, and
  `write_to_file` round-tripping the generated text.
* `tests/chapters/ch13/test_factory_rollout_policies.py` -- entirely new.
  Statistical/format checks for the per-scenario rollout policies
  (jumper: ~uniform over 2 actions; lane_change's `zero_or_random`: ~80%+
  biased toward ZERO, NOT uniform -- and specifically the policy actually
  wired into every lane_change dependency/runner, not the unused plain
  `random` policy) and the random node-naming functions (mostly-distinct
  names at a sample size well below their name-space size).
* `tests/chapters/ch13/test_runner_smoke.py` -- new, following
  ch10/ch11/ch12 precedent. `runner_searcher_jumper` uses Java's own small
  100-iteration default; `runner_searcher_lane` uses a small 1,000-
  iteration override (Java's default is 50,000 -- a runner smoke test
  must not run that literally, same reasoning as section 2);
  `runner_dot_file_generator` has no search at all. `AnimationLaneChange`
  runner is intentionally skipped (out of scope per CLAUDE.md and
  ch13-analysis.md section 2).

## 5. Assumed chapter-13 module paths (for chapter-converter)

Every test file's own docstring documents its specific assumed interface
in detail; this is a flat index for convenience. All under
`src/chapters/ch13/` unless noted, `snake_case`, no getters/wrapper
classes per CLAUDE.md. Java's `Node`/`NodeInfo`/`Family` 3-way split
collapses into one `Node` class; `Path`/`PathInfo` collapses into one
`Path` class; `Tree`/`TreeInfo` collapses into one `Tree` class
(ch13-analysis.md section 9/10). Derived/computed accessors (e.g.
`node.value()`, `path.returns(discount)`, `tree.depth()`) are kept as
Java-mirroring methods-with-parens, matching this repo's established
`ExperiencePendulum` precedent; genuinely STORED fields (e.g.
`node.parent`, `node.children`, `path.nodes`, `tree.root`,
`environment.parameters`) are plain attributes, per CLAUDE.md's
"avoid unnecessary getters".

```
domain/environment/experience.py            Experience(state, action, reward, state_new, is_terminal, is_fail)
                                              .of(state, action, step_return) / .no_term(state, action, reward, state_new)
domain/environment/step_return.py            StepReturn(state_new, is_terminal, is_fail, reward) -- plain dataclass
domain/environment/environment_i.py          EnvironmentI protocol (duck-typed, no isinstance use anywhere)

domain/tree/node.py                          Node -- see section 1 assumed-API note in test_node.py
domain/tree/statistics.py                    Statistics(count, value), .update(learning_rate, single_return)
domain/tree/tree.py                          Tree -- folds TreeInfo, see test_tree.py

domain/searcher/searcher_parameters.py       SearcherParameters (uct_exploration, max_tree_depth, max_depth,
                                              max_iterations, discount_normal, discount_defensive,
                                              learning_rate_normal, learning_rate_defensive)
domain/searcher/outer_dependencies.py        OuterDependencies(searcher_settings, environment, name_function, rollout_policy)
domain/searcher/searcher.py                  Searcher.of(outer_dependencies), .search(root) -> Tree (NO animation param)
domain/searcher/selector.py                  Selector.of(searcher_settings), .select_from_tried_actions/.select_greedy_from_tried_actions
domain/searcher/expander.py                  Expander.of(environment, name_function), .expand(node) -> Node
domain/searcher/simulator.py                 Simulator.of(environment, rollout_policy, searcher_settings), .simulate(node, path) -> Path
domain/searcher/back_propagator.py           BackPropagator.of(searcher_settings), .update(path) -> bool (is_defensive_backup)
domain/searcher/path.py                      Path -- folds PathInfo, see test_path.py
domain/searcher/optimal_path_extractor.py    OptimalPathExtractor.of(outer_dependencies), .extract(root) -> Path

implem/jumper/action_jumper.py               ActionJumper (Enum: UP, N), .actions()
implem/jumper/state_jumper.py                StateJumper(height, x_pos) -- plain dataclass, FULL equality (do not
                                              replicate Java's hashCode-ignores-x_pos quirk)
implem/jumper/jumper_parameters.py           JumperParameters (max_height, max_pos, reward_coin, reward_not_coin,
                                              reward_fail, pos_with_coins)
implem/jumper/environment_jumper.py          EnvironmentJumper.of(parameters)

implem/lane_change/action_lane.py            ActionLane (Enum: NEG, ZERO, POS), .actions()
implem/lane_change/state_lane.py             StateLane(x, y, heading_angle_dot, heading_angle, time), .of(...)/.of_with_time(...)/.copy()
implem/lane_change/lane_change_parameters.py LaneChangeParameters (wheel_base, speed, time_max, y_pos_desired,
                                              y_pos_desired_margin, y_pos_ditch, r_fail, r_change_steering,
                                              r_correct_y_pos, time_step)
implem/lane_change/environment_lane.py       EnvironmentLane.create(parameters)  -- Java names this "create", not "of"; preserved 1:1

factory/jumper/jumper_parameters_factory.py           produce()
factory/jumper/factory_searcher_parameters_jumper.py  test() / runner(max_iterations, runner_settings)
factory/jumper/factory_name_function_jumper.py        rand_3_digit_climber(experience) -> str
factory/jumper/factory_rollout_policy_jumper.py       rollout_policy(state) -> action
factory/jumper/factory_tree_jumper.py                 only_root() / tiny_tree()
factory/jumper/factory_dependencies_jumper.py         test() / runner(max_iterations, runner_settings)
factory/jumper/runner_settings.py                     RunnerSettings(uct_exploration, discount_defensive, learning_rate_defensive)
factory/jumper/factory_experience_list.py             experience_list_jumper_non_fail_end(new_node) / experience_list_jumper_fail_end(new_node)

factory/lane_change/lane_change_parameters_factory.py       produce()
factory/lane_change/factory_searcher_settings_lane_change.py test() / animation()
factory/lane_change/factory_name_function_lane_change.py    rand_5_digit_lane(experience) -> str
factory/lane_change/factory_rollout_policy_lane_change.py   random(state) -> action / zero_or_random(state) -> action (the one actually used)
factory/lane_change/factory_tree_lane_change.py             only_root()
factory/lane_change/factory_dependencies_lane_change.py     lane_test() / runner() / animation()

plotting/dot_file_generator.py               DotFileGenerator.init(max_depth=None), .generate_dot(tree, best_path=None) -> str, .write_to_file(path, text)

run/ch13/runner_searcher_jumper.py           main(max_iterations=100, show=False) -> (tree, path_nodes)
run/ch13/runner_searcher_lane.py             main(max_iterations=1000, show=False) -> (tree, path_nodes, ax_angles, ax_position)
run/ch13/runner_dot_file_generator.py        main(show=False) -> dot_text
# no runner_searcher_lane_animation.py -- animation out of scope
```

## 6. Unresolved ambiguities / flags for later agents

* **`Path`/`PathInfo` folding choice**: section 9 of `ch13-analysis.md`
  explicitly suggests folding `PathInfo`'s methods directly onto `Path`
  (mirroring the `Node`/`NodeInfo`/`Family` folding), so these tests
  assume `path.returns(...)`, `path.length()`, etc. live directly on
  `Path` with no separate `.info()` indirection. If `chapter-converter`
  prefers keeping a separate info wrapper (closer to a 1:1 Java port),
  every test in `test_path.py`, `test_back_propagator.py`,
  `test_simulator.py`, and the `.nodes`/`.length()` accesses in
  `test_searcher_jumper.py`/`test_searcher_lane.py`/
  `test_optimal_path_extractor.py` would need a mechanical `.info()`
  insertion -- flagged explicitly rather than silently guessed either way
  further.
* **`OuterDependencies` construction**: assumed to be a plain dataclass
  constructible directly with 4 keyword arguments (no Lombok-style
  builder needed in Python) -- used directly in `test_searcher_lane.py`
  and `test_optimal_path_extractor.py` to build reduced/dummy dependency
  bundles. If chapter-converter uses a different construction mechanism
  (e.g. a `.of(...)` factory), those two files' direct-construction calls
  will need updating.
* **`factory_rollout_policy_lane_change.random` naming risk**: Java names
  the plain uniform-over-3-actions policy `random`, matching Python's
  stdlib module name. This chapter's tests never import that specific
  name (only `zero_or_random`, the one actually used in production), so
  no test is affected either way, but `chapter-converter` should avoid
  `import random` inside a module that also defines a top-level `random`
  function/value, or rename it (e.g. `uniform_random`) -- flagged per
  CLAUDE.md's instruction to report such things rather than silently
  resolve them.
* **`EnvironmentLane.create` vs. `EnvironmentJumper.of`**: Java itself is
  inconsistent between the two scenario environments' factory-method
  names; both are preserved 1:1 rather than "fixed" to a single
  convention, since ch13-analysis.md flags no behavioral reason to
  unify them.
* **`test_searcher_lane.py`'s `MAX_ITERATIONS=3_000`** is an unverified
  judgment call (see section 2) -- the single most likely test in this
  chapter to need a follow-up tuning pass from python-fixer.
