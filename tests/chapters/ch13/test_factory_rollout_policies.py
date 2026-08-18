"""NEW tests for the per-scenario rollout policies and node-naming
functions -- small but behaviorally important pieces flagged explicitly
in ``claude/translation/ch13-analysis.md`` section 6: rollout policies are
NOT always uniform-random, and node names must stay unique-ish.

Java references:
``chapters.ch13.factory.jumper.FactoryRolloutPolicyJumper`` (uniform-random
over jumper's 2 actions), ``chapters.ch13.factory.lane_change
.FactoryRolloutPolicyLaneChange`` (``zeroOrRandom`` -- 80% ``ZERO``, the
other 20% split uniformly across all 3 actions including ``ZERO`` itself,
so ``ZERO`` in total is picked ~86.7% of the time; this is the ONLY
rollout policy actually wired into any lane_change dependency/runner, per
section 2's factory notes -- NOT the plain ``random`` policy).
``chapters.ch13.factory.jumper.FactoryNameFunctionJumper``/
``FactoryNameFunctionLaneChange`` (random 3-digit / 5-digit string names).

These are coarse statistical/format checks, not exact-probability
assertions (unseeded randomness, per ch13-analysis.md section 6 -- no
seeded RNG is used anywhere in this chapter).
"""
from collections import Counter

from src.chapters.ch13.factory.jumper.factory_name_function_jumper import rand_3_digit_climber
from src.chapters.ch13.factory.jumper.factory_rollout_policy_jumper import rollout_policy as jumper_rollout_policy
from src.chapters.ch13.factory.lane_change.factory_name_function_lane_change import rand_5_digit_lane
from src.chapters.ch13.factory.lane_change.factory_rollout_policy_lane_change import zero_or_random
from src.chapters.ch13.implem.jumper.action_jumper import ActionJumper
from src.chapters.ch13.implem.jumper.state_jumper import StateJumper
from src.chapters.ch13.implem.lane_change.action_lane import ActionLane
from src.chapters.ch13.implem.lane_change.state_lane import StateLane

N_SAMPLES = 2000


def test_jumper_rollout_policy_is_roughly_uniform_over_both_actions():
    state = StateJumper.zero_height()
    counts = Counter(jumper_rollout_policy(state) for _ in range(N_SAMPLES))
    assert set(counts) == {ActionJumper.UP, ActionJumper.N}
    fraction_up = counts[ActionJumper.UP] / N_SAMPLES
    assert 0.4 < fraction_up < 0.6


def test_lane_change_zero_or_random_is_heavily_biased_toward_zero():
    """80% chance of ZERO, only 20% split between NEG/POS/ZERO again --
    NOT uniform-random. This materially biases the simulation phase and
    must not be 'simplified' to a uniform rollout."""
    state = StateLane.of(0, 0, 0, 0)
    counts = Counter(zero_or_random(state) for _ in range(N_SAMPLES))
    fraction_zero = counts[ActionLane.ZERO] / N_SAMPLES
    assert fraction_zero > 0.7  # well above uniform (1/3), consistent with an 80%-biased draw


def test_lane_change_zero_or_random_can_still_pick_neg_and_pos():
    state = StateLane.of(0, 0, 0, 0)
    counts = Counter(zero_or_random(state) for _ in range(N_SAMPLES))
    assert counts[ActionLane.NEG] > 0
    assert counts[ActionLane.POS] > 0


def test_jumper_name_function_produces_distinct_names_most_of_the_time():
    names = {rand_3_digit_climber(None) for _ in range(200)}
    # Collision risk is nonzero but should be negligible at this sample size
    # against a ~1000-value name space (ch13-analysis.md section 6).
    assert len(names) > 150


def test_lane_change_name_function_produces_distinct_names_most_of_the_time():
    names = {rand_5_digit_lane(None) for _ in range(200)}
    assert len(names) > 190
