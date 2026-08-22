# Chapter 2 Fix Log

## Iteration 1

**Failure**

`tests/chapters/ch2/test_function_fitter.py::test_read_list_preserves_order_and_length`

Trained `FitterFunctionOutput` at x = -10.0, 0.0, 10.0 (`range=10.0`,
`delta_x=1.0`, `margin=0.2`), then read back the same three x values via
`read_list`. Expected `[0.0, 0.5, 1.0]`, got `[0.0, 0.5, 0.0]` -- the
x=10.0 sample read back as the untouched default (0.0) instead of the
trained value (1.0).

**Root cause classification**: incorrect translated test (not a
translation bug). Specifically, a new, non-Java-derived test whose
expectation does not account for an edge-case interaction that is
inherent to the original algorithm.

**Investigation**

Read the Java reference directly:

* `C:\JavaCode\relexp-java\src\main\java\chapters\ch2\impl\function_fitting\FitterOutCalculator.java`
  (lines 20-27) -- `produceOutput` maps each x through
  `MathUtil.clip(x, -range, range - margin)` before calling
  `fitter.read(...)`. This is the Java equivalent of Python's
  `read_list`, and it applies the exact same asymmetric clip (margin
  subtracted only from the upper bound) that
  `src/chapters/ch2/impl/function_fitting/fitter_function_output.py::read_list`
  already implements. Confirmed byte-for-byte equivalent -- not a
  Python defect.
* `C:\JavaCode\relexp-java\src\main\java\chapters\ch2\factory\FitterFunctionFactory.java`
  and `FittingParametersFactory.java` -- confirm the production
  `BucketFinder.of(Range.closed(-range, range), dx)` (closed interval,
  `dx=1.0`) and default params (`range=10.0`, `margin=0.2`) used in
  practice, matching the Python `BucketFinder.closed` translation.
* With `range=10.0`, `delta_x=1.0`, x = 10.0 is the *sole* member of a
  singleton edge bucket (bucket index 20, since `BucketFinder.closed`
  treats the closed upper endpoint as its own bucket, distinct from
  `[9, 10)`'s bucket 19 -- verified in
  `src/core/gadget/math/bucket_finder.py::get_bucket`,
  `floor((10.0 - (-10.0)) / 1.0) = 20`). Because `read_list`/
  `produceOutput` clip every query to at most `range - margin = 9.8`
  before reading, no query value can ever land back in bucket 20 after
  clipping. This makes bucket 20 structurally unreachable through the
  list-read path -- in Java exactly as much as in Python.
* `C:\JavaCode\relexp-java\src\test\java\chapters\ch2\TestFunctionFitter.java`
  -- the one Java test for this class only calls the unclipped scalar
  `fitter.read(10)` (not the list-read `produceOutput`/`read_list`
  path), so it never exercises this edge case. No Java test or runner
  (`RunnerSigmoidFunctionFitter.java`, random-sampled training data in
  `(-range, range)`, never trains exactly at the boundary and then
  queries it back through the clipped list-read path) exhibits this
  interaction either.
* The neighboring **passing** Python test
  `test_read_list_clips_inputs_before_lookup` already encodes and
  relies on the same clipping behavior (training at 9.9, reading back
  via a query clipped to 9.8, landing in the same bucket 19) -- proof
  the clipping behavior itself is correct and intentional, and that the
  failing test's expectation (recovering the boundary-trained value
  exactly at `x = range` through `read_list`) is the outlier.

**Conclusion**: Python's `read_list` correctly matches Java's
`produceOutput`. The failing test's expectation is the bug: it assumes
`read_list` can recover a sample trained at exactly the range boundary,
which is impossible by construction of the clip formula in both
languages.

**Change**

`tests/chapters/ch2/test_function_fitter.py::test_read_list_preserves_order_and_length`:
changed the upper training sample from `data.add_list_in([10.0], 1.0)`
to `data.add_list_in([9.9], 1.0)`. This keeps the training sample in
bucket 19 -- the same bucket the clipped query `10.0 -> 9.8` resolves
to -- so the test still exercises `read_list`'s actual purpose (order
and length preservation across `[-10.0, 0.0, 10.0]`) without relying on
the structurally-unreachable boundary bucket. The query list itself
(`xs = [-10.0, 0.0, 10.0]`) and the expected output
(`[0.0, 0.5, 1.0]`) were left unchanged. A docstring was added
explaining exactly why, referencing the Java source and the sibling
test `test_read_list_clips_inputs_before_lookup` that already relies on
the same pattern.

No production code was modified.

**Test/runner result**

```
python -m pytest tests/chapters/ch2/test_function_fitter.py::test_read_list_preserves_order_and_length -v
1 passed
```

```
python -m pytest tests/ -v
65 passed, 0 failed
```

No regressions; full suite is green.
