"""Tests for ``domain.trainer_dep.episode_info.EpisodeInfo``.

Java reference: chapters.ch6.domain.trainer_dep.episode_generator.EpisodeInfo
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch6\\domain\\trainer_dep\\episode_generator\\EpisodeInfo.java)

No dedicated Java test exists for this class in isolation -- it is only
exercised indirectly through ``TestMultiStepMemoryUpdater`` (via
``ReturnCalculator``) and ``TestMultiStepResultsGeneratorGrid`` (via
``MultiStepResultsGeneratorGrid``). Added directly per this agent's spec
("state transitions... incorrect max/argmax behavior... update ordering")
because ``EpisodeInfo`` is the single shared low-level building block both
the during-episode (``ReturnCalculator``) and after-episode/state-predictor
(``MultiStepResultsGeneratorGrid``) paths depend on for their reward-window
and future-state/-action lookups -- an off-by-one error here would
silently corrupt BOTH n-step-return code paths identically, so it deserves
its own precise, boundary-focused pin.

Also pins ``is_first_visit`` exactly (ch6-analysis.md section 6): this is
the mechanism that makes the after-episode trainer's first-visit gating
possible ("skip repeat visits to the same (state,action) within one
episode") -- the during-episode trainer applies every update unconditionally
and never calls this method at all (no first-visit check), a genuine
algorithmic difference between the two variants that must be preserved,
not just a timing difference.

Java (for reference):

    isFirstVisit(sa, listPosition):
        iFirst = index of the FIRST experience in the whole list whose
                 (state, action) equals sa, or 0 if none found
        return listPosition == iFirst

    getRewards(time, idxEnd):
        # inclusive of `time`, inclusive of min(idxEnd-1, nExperiences-1)
        return rewards[time : min(idxEnd - 1, nExperiences - 1) + 1]

    getStateFutureOptional(idxEnd):
        return empty if idxEnd > nExperiences - 1 else Some(stateNewAtTime(idxEnd - 1))

    isIndexOutSide(idxEnd):
        return idxEnd > nExperiences - 1
"""
import pytest

from src.chapters.ch6.domain.trainer_dep.episode_info import EpisodeInfo
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.experience_grid import ExperienceGrid
from src.core.gridrl.state_action_grid import StateActionGrid
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.step_return_grid import StepReturnGrid

ACTION = ActionGrid.E


def _experience(x, reward=1.0, is_terminal=False):
    return ExperienceGrid.of_sarsa(
        StateGrid.of(x, 1), ACTION,
        StepReturnGrid.of(StateGrid.of(x + 1, 1), is_fail=False, is_terminal=is_terminal, reward=reward),
        ACTION,
    )


@pytest.fixture
def six_step_chain():
    """States (0,1)..(5,1), reward 1 each step, last step terminal --
    the exact fixture shape used by TestMultiStepMemoryUpdater.java."""
    return [_experience(x) for x in range(5)] + [_experience(5, is_terminal=True)]


def test_n_steps_and_rewards(six_step_chain):
    info = EpisodeInfo.of(six_step_chain)
    assert info.n_steps() == 6
    assert info.rewards() == [1.0] * 6
    assert info.sum_rewards() == pytest.approx(6.0)


def test_end_experience_is_the_last_and_terminal(six_step_chain):
    info = EpisodeInfo.of(six_step_chain)
    end = info.end_experience()
    assert end.state == StateGrid.of(5, 1)
    assert end.is_transition_to_terminal() is True


def test_experience_reward_and_state_new_at_time(six_step_chain):
    info = EpisodeInfo.of(six_step_chain)
    assert info.experience_at_time(2).state == StateGrid.of(2, 1)
    assert info.reward_at_time(2) == pytest.approx(1.0)
    assert info.state_new_at_time(2) == StateGrid.of(3, 1)
    assert info.action_new_at_time(2) == ACTION


def test_get_rewards_window_is_inclusive_of_both_ends_within_bounds(six_step_chain):
    info = EpisodeInfo.of(six_step_chain)
    # backupHorizon=3 at time=0 -> idxEnd=3 -> rewards at indices [0,1,2]
    assert info.get_rewards(time=0, idx_end=3) == [1.0, 1.0, 1.0]


def test_get_rewards_window_is_truncated_at_the_episode_end(six_step_chain):
    """time=5, idxEnd=5+3=8 -- window would run past the 6-experience
    episode, so it must be truncated to just the last reward, not raise
    or return an empty/overrun list (classic off-by-one risk)."""
    info = EpisodeInfo.of(six_step_chain)
    assert info.get_rewards(time=5, idx_end=8) == [1.0]


def test_get_rewards_window_of_size_one_for_horizon_one(six_step_chain):
    info = EpisodeInfo.of(six_step_chain)
    assert info.get_rewards(time=2, idx_end=3) == [1.0]


def test_is_index_outside_boundary(six_step_chain):
    info = EpisodeInfo.of(six_step_chain)
    # nExperiences=6 -> isIndexOutSide(idxEnd) = idxEnd > nExperiences-1 = idxEnd > 5
    assert info.is_index_outside(5) is False   # last valid index (uses experience[4])
    assert info.is_index_outside(6) is True    # one past the last experience


def test_get_state_future_optional_present_when_inside(six_step_chain):
    info = EpisodeInfo.of(six_step_chain)
    # idxEnd=1 -> stateNewAtTime(0) -> (1,1)
    assert info.get_state_future_optional(1) == StateGrid.of(1, 1)


def test_get_state_future_optional_absent_when_outside(six_step_chain):
    info = EpisodeInfo.of(six_step_chain)
    assert info.get_state_future_optional(7) is None


def test_get_state_future_optional_at_the_exact_boundary_is_still_present(six_step_chain):
    """idxEnd == nExperiences-1 (5) is the LAST index still INSIDE
    (isIndexOutSide checks idxEnd > nExperiences-1, i.e. idxEnd > 5) --
    so idxEnd=5 must resolve to stateNewAtTime(4), not be treated as out
    of range; idxEnd=6 (== nExperiences) IS out of range, a classic
    off-by-one boundary a translation could easily get backwards."""
    info = EpisodeInfo.of(six_step_chain)
    assert info.get_state_future_optional(5) == StateGrid.of(5, 1)
    assert info.get_state_future_optional(6) is None


def test_get_action_future_optional_mirrors_state_future(six_step_chain):
    info = EpisodeInfo.of(six_step_chain)
    assert info.get_action_future_optional(1) == ACTION
    assert info.get_action_future_optional(7) is None


def test_is_first_visit_true_for_the_first_occurrence():
    sa_repeated = StateActionGrid.of(StateGrid.of(9, 9), ActionGrid.N)
    experiences = [
        ExperienceGrid.of_sarsa(sa_repeated.state, sa_repeated.action,
                                 StepReturnGrid.of_not_terminal(StateGrid.of(0, 0), 0.0), ActionGrid.N),
        _experience(0),
        ExperienceGrid.of_sarsa(sa_repeated.state, sa_repeated.action,
                                 StepReturnGrid.of_not_terminal(StateGrid.of(0, 0), 0.0), ActionGrid.N),
    ]
    info = EpisodeInfo.of(experiences)
    assert info.is_first_visit(sa_repeated, 0) is True


def test_is_first_visit_false_for_a_later_repeat_visit():
    """This is the exact mechanism the AFTER-episode trainer relies on to
    skip repeat (state,action) updates within one episode; the
    DURING-episode trainer never calls this at all and updates every tau
    unconditionally -- a genuine algorithmic difference, not just timing
    (ch6-analysis.md section 6)."""
    sa_repeated = StateActionGrid.of(StateGrid.of(9, 9), ActionGrid.N)
    experiences = [
        ExperienceGrid.of_sarsa(sa_repeated.state, sa_repeated.action,
                                 StepReturnGrid.of_not_terminal(StateGrid.of(0, 0), 0.0), ActionGrid.N),
        _experience(0),
        ExperienceGrid.of_sarsa(sa_repeated.state, sa_repeated.action,
                                 StepReturnGrid.of_not_terminal(StateGrid.of(0, 0), 0.0), ActionGrid.N),
    ]
    info = EpisodeInfo.of(experiences)
    assert info.is_first_visit(sa_repeated, 2) is False


def test_is_first_visit_true_for_a_state_action_visited_exactly_once(six_step_chain):
    info = EpisodeInfo.of(six_step_chain)
    sa = StateActionGrid.of(StateGrid.of(3, 1), ACTION)
    assert info.is_first_visit(sa, 3) is True
