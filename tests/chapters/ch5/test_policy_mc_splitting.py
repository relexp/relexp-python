"""Tests for ``implem.splitting.policy_mc_splitting_optimal.PolicyMcSplittingOptimal``
and ``implem.splitting.policy_mc_splitting_random.PolicyMcSplittingRandom``.

Java references: chapters.ch5.implem.splitting.PolicyMcSplittingOptimal,
PolicyMcSplittingRandom
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch5\\implem\\splitting\\PolicyMcSplittingOptimal.java,
 PolicyMcSplittingRandom.java)

No Java test exists. Both are thin adapters that convert
``StateSplittingMc`` -> chapter 3's ``StateGrid``, delegate to chapter
3's already-tested ``SplittingPathPolicyOptimal``/``SplittingPathPolicyRandom``
(tests/chapters/ch3/test_splitting_path_policy_optimal.py,
test_splitting_path_policy_random.py), then convert the resulting
``ActionGrid`` back to ``ActionSplittingMc``. These tests confirm the
round-trip is faithful, mirroring test_environment_splitting_mc.py's
adapter-fidelity approach.
"""
from src.chapters.ch3.factory.environment_parameters_splitting_factory import (
    produce as produce_ch3_parameters,
)
from src.chapters.ch3.policies.splitting_path_policy import SplittingPathPolicyOptimal
from src.chapters.ch5.implem.splitting.action_splitting_mc import ActionSplittingMc
from src.chapters.ch5.implem.splitting.policy_mc_splitting_optimal import (
    PolicyMcSplittingOptimal,
)
from src.chapters.ch5.implem.splitting.policy_mc_splitting_random import (
    PolicyMcSplittingRandom,
)
from src.chapters.ch5.implem.splitting.state_splitting_mc import StateSplittingMc
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid


def test_optimal_policy_matches_chapter_3s_optimal_policy_at_every_state():
    parameters = produce_ch3_parameters()
    ch3_policy = SplittingPathPolicyOptimal.of(parameters)
    ch5_policy = PolicyMcSplittingOptimal.create(parameters)
    for x, y in [(0, 1), (1, 1), (2, 1), (2, 2), (2, 0), (4, 2), (4, 0)]:
        expected = ch3_policy.choose_action(StateGrid.of(x, y))
        actual = ch5_policy.choose_action(StateSplittingMc.of(x, y))
        assert actual == ActionSplittingMc.of(expected)


def test_optimal_policy_goes_north_at_the_split_state():
    parameters = produce_ch3_parameters()
    ch5_policy = PolicyMcSplittingOptimal.create(parameters)
    assert ch5_policy.choose_action(StateSplittingMc.of(2, 1)) == ActionSplittingMc.of(ActionGrid.N)


def test_random_policy_only_ever_returns_valid_actions():
    parameters = produce_ch3_parameters()
    ch5_policy = PolicyMcSplittingRandom.create(parameters)
    valid_actions = {
        ActionSplittingMc.of(a) for a in (ActionGrid.N, ActionGrid.E, ActionGrid.S)
    }
    for _ in range(50):
        assert ch5_policy.choose_action(StateSplittingMc.of(2, 1)) in valid_actions


def test_random_policy_at_the_split_state_eventually_picks_both_north_and_south():
    parameters = produce_ch3_parameters()
    ch5_policy = PolicyMcSplittingRandom.create(parameters)
    draws = {ch5_policy.choose_action(StateSplittingMc.of(2, 1)) for _ in range(200)}
    assert ActionSplittingMc.of(ActionGrid.N) in draws
    assert ActionSplittingMc.of(ActionGrid.S) in draws
