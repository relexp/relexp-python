"""Direct unit tests for ``domain.policy_evaluator.experiences_info.is_first_visit``.

Java reference: chapters.ch5.domain.policy_evaluator.ExperiencesInfo
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch5\\domain\\policy_evaluator\\ExperiencesInfo.java)

No Java test exists for this class; added per this agent's spec and
ch5-analysis.md section 2/9 ("easy to get backwards"). Java:

    isFirstVisit(state, listPosition, experiences):
        iFirst = index of the EARLIEST experience in the WHOLE episode
                 whose .state() equals `state` (IntStream...findFirst()
                 .orElse(0) -- defaults to 0 if `state` never occurs at
                 all in `experiences`)
        return listPosition == iFirst

This is deliberately "earliest FORWARD-chronological index", evaluated
fresh on every call (it re-scans the whole list every time, it is not
memoized) -- the policy evaluators call this once per backward step
(chapters.ch5.domain.policy_evaluator.StatePolicyEvaluationMc /
StateActionPolicyEvaluationMc), so getting this backwards (e.g. treating
it as "is this the LAST occurrence", which is what a naive backward-walk
implementation might accidentally do) would silently turn first-visit MC
into a subtly different algorithm.

Expected Python shape: ``is_first_visit(state, list_position, experiences:
list[ExperienceMc]) -> bool``, module-level function (mirrors Java's
static method; no need for a wrapping class per CLAUDE.md's "avoid
unnecessary... wrapper classes").
"""
from src.chapters.ch5.domain.environment.environment_mc import (
    ExperienceMc,
    StepReturnMc,
)
from src.chapters.ch5.domain.policy_evaluator.experiences_info import is_first_visit


def _experience(state, reward=0.0, is_terminal=False):
    sr = StepReturnMc.of(s_next=state, is_fail=False, is_terminal=is_terminal, reward=reward)
    return ExperienceMc.of(state, "action", sr)


def test_single_occurrence_is_always_first_visit():
    experiences = [_experience("A"), _experience("B"), _experience("C")]
    assert is_first_visit("B", 1, experiences) is True


def test_earliest_occurrence_of_a_repeated_state_is_first_visit():
    # A occurs at index 0 and index 2 -- only index 0 is the first visit.
    experiences = [_experience("A"), _experience("B"), _experience("A")]
    assert is_first_visit("A", 0, experiences) is True


def test_later_occurrence_of_a_repeated_state_is_not_first_visit():
    experiences = [_experience("A"), _experience("B"), _experience("A")]
    assert is_first_visit("A", 2, experiences) is False


def test_first_visit_is_determined_by_forward_chronological_order_not_by_list_position_alone():
    """Regression guard against a backward-walk-oriented bug: swap which
    index is queried -- position 2 (the LAST occurrence of A) must never
    be reported as the first visit, no matter which position the caller
    happens to be examining."""
    experiences = [_experience("A"), _experience("A"), _experience("B")]
    assert is_first_visit("A", 0, experiences) is True
    assert is_first_visit("A", 1, experiences) is False


def test_state_not_present_in_experiences_defaults_to_index_zero():
    """Pins Java's ``.orElse(0)`` fallback literally: querying a state
    that never occurs in `experiences` treats the "first occurrence" as
    index 0 -- so is_first_visit is True only when list_position==0."""
    experiences = [_experience("A"), _experience("B")]
    assert is_first_visit("Z", 0, experiences) is True
    assert is_first_visit("Z", 1, experiences) is False


def test_three_occurrences_only_the_earliest_is_first_visit():
    experiences = [_experience("A"), _experience("A"), _experience("A")]
    assert is_first_visit("A", 0, experiences) is True
    assert is_first_visit("A", 1, experiences) is False
    assert is_first_visit("A", 2, experiences) is False
