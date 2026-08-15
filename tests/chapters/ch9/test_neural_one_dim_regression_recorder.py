"""Tests for the ch9 neural-regression measures/enum/recorder trio.

Java references (no dedicated Java test exists for any of these --
ch9-analysis.md section 7):
* chapters.ch9.plotting.MeasuresOneDimRegressionNeural (record)
  (C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch9\\plotting\\MeasuresOneDimRegressionNeural.java)
* chapters.ch9.plotting.MeasuresOneDimRegressionNeuralEnum
* chapters.ch9.plotting.NeuralOneDimRegressionRecorder

Field-naming note preserved from ch9-analysis.md section 3:
``value_left``/``value_right`` refer to the prediction at x=1 vs x=10
(``EVAL_IN[IDX_IN1=0]``/``EVAL_IN[IDX_IN10=3]``) -- NOT a left/right pair
around some center. ``error`` is the MSE loss (Java: ``model.score()``).

Mirrors the equivalent ch8 pattern
(``src/chapters/ch8/plotting/measures_parking_training*.py``,
``recorder_trainer_parking.py``) per CLAUDE.md's "keep the Python
project conceptually close to the Java project" and this codebase's
established enum-with-description-and-extractor idiom.

Assumed module paths:
``src/chapters/ch9/plotting/measures_one_dim_regression_neural.py``
    dataclass ``MeasuresOneDimRegressionNeural(error, value_left, value_right)``
``src/chapters/ch9/plotting/measures_one_dim_regression_neural_enum.py``
    ``MeasuresOneDimRegressionNeuralEnum`` with members LOSS, PRED1, PRED10,
    each exposing ``.description`` (str) and ``.map_function``
    (Callable[[MeasuresOneDimRegressionNeural], float])
``src/chapters/ch9/plotting/neural_one_dim_regression_recorder.py``
    ``NeuralOneDimRegressionRecorder`` with ``empty()``, ``add(measures)``,
    ``trajectory(measure)``, ``measures_list``
"""
import pytest

from src.chapters.ch9.plotting.measures_one_dim_regression_neural import (
    MeasuresOneDimRegressionNeural,
)
from src.chapters.ch9.plotting.measures_one_dim_regression_neural_enum import (
    MeasuresOneDimRegressionNeuralEnum,
)
from src.chapters.ch9.plotting.neural_one_dim_regression_recorder import (
    NeuralOneDimRegressionRecorder,
)


def test_measures_holds_error_and_both_evaluation_points():
    m = MeasuresOneDimRegressionNeural(error=0.5, value_left=1.1, value_right=9.8)
    assert m.error == pytest.approx(0.5)
    assert m.value_left == pytest.approx(1.1)
    assert m.value_right == pytest.approx(9.8)


def test_enum_has_the_three_documented_measures():
    names = {m.name for m in MeasuresOneDimRegressionNeuralEnum}
    assert names == {"LOSS", "PRED1", "PRED10"}


def test_enum_descriptions_are_non_empty_strings():
    for measure in MeasuresOneDimRegressionNeuralEnum:
        assert isinstance(measure.description, str)
        assert measure.description != ""


def test_enum_extractors_read_the_correct_field():
    m = MeasuresOneDimRegressionNeural(error=0.5, value_left=1.1, value_right=9.8)
    assert MeasuresOneDimRegressionNeuralEnum.LOSS.map_function(m) == pytest.approx(0.5)
    assert MeasuresOneDimRegressionNeuralEnum.PRED1.map_function(m) == pytest.approx(1.1)
    assert MeasuresOneDimRegressionNeuralEnum.PRED10.map_function(m) == pytest.approx(9.8)


def test_recorder_empty_has_no_measures():
    recorder = NeuralOneDimRegressionRecorder.empty()
    assert recorder.measures_list == []


def test_recorder_add_appends_in_order():
    recorder = NeuralOneDimRegressionRecorder.empty()
    recorder.add(MeasuresOneDimRegressionNeural(error=1.0, value_left=0.0, value_right=0.0))
    recorder.add(MeasuresOneDimRegressionNeural(error=0.5, value_left=0.5, value_right=5.0))
    assert len(recorder.measures_list) == 2
    assert recorder.measures_list[0].error == pytest.approx(1.0)
    assert recorder.measures_list[1].error == pytest.approx(0.5)


def test_recorder_trajectory_maps_the_requested_measure():
    recorder = NeuralOneDimRegressionRecorder.empty()
    recorder.add(MeasuresOneDimRegressionNeural(error=1.0, value_left=0.2, value_right=8.0))
    recorder.add(MeasuresOneDimRegressionNeural(error=0.5, value_left=0.6, value_right=9.0))
    assert recorder.trajectory(MeasuresOneDimRegressionNeuralEnum.LOSS) == pytest.approx([1.0, 0.5])
    assert recorder.trajectory(MeasuresOneDimRegressionNeuralEnum.PRED1) == pytest.approx([0.2, 0.6])
    assert recorder.trajectory(MeasuresOneDimRegressionNeuralEnum.PRED10) == pytest.approx([8.0, 9.0])


def test_two_empty_recorders_do_not_share_state():
    first = NeuralOneDimRegressionRecorder.empty()
    second = NeuralOneDimRegressionRecorder.empty()
    first.add(MeasuresOneDimRegressionNeural(error=1.0, value_left=0.0, value_right=0.0))
    assert second.measures_list == []
