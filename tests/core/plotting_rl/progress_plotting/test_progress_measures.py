"""Tests for the new ``core.plotting_rl.progress_plotting.ProgressMeasures``.

Java reference: core.plotting_rl.progress_plotting.ProgressMeasures
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\plotting_rl\\progress_plotting\\ProgressMeasures.java)

A ``@Builder @With record`` where every field is boxed (``Double``,
``Integer``) and most fields are simply never populated by a given
chapter (ch4 only ever sets ``sumRewards``/``nSteps``/``tdError``/``tdBestAction``
-- ``tdErrorClipped``/``gradMean``/``gradMeanClipped``/``stdActor``/``nMemory``
are for other chapters, e.g. gradient-based agents in ch8-14). Per
ch4-analysis.md section 4/9: translated as a dataclass with every field
``Optional[...] = None`` -- "do not over-build the unused fields."

No direct Java test exists; added per this agent's spec ("parameter
handling"). This test only pins the container shape (defaults, that
fields round-trip); the RL-meaningful computation lives in
``ProgressMeasuresExtractorGrid`` (test_progress_measures_extractor_grid.py).
"""
from src.core.plotting_rl.progress_plotting.progress_measures import ProgressMeasures


def test_unset_fields_default_to_none():
    pm = ProgressMeasures()
    assert pm.sum_rewards is None
    assert pm.n_steps is None
    assert pm.td_error is None
    assert pm.td_best_action is None
    assert pm.td_error_clipped is None
    assert pm.grad_mean is None
    assert pm.grad_mean_clipped is None
    assert pm.std_actor is None
    assert pm.n_memory is None


def test_fields_used_by_chapter_4_round_trip():
    pm = ProgressMeasures(sum_rewards=-12.0, n_steps=8, td_error=0.5, td_best_action=0.25)
    assert pm.sum_rewards == -12.0
    assert pm.n_steps == 8
    assert pm.td_error == 0.5
    assert pm.td_best_action == 0.25
    # untouched fields still default
    assert pm.n_memory is None
