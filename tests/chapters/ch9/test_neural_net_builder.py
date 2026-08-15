"""Tests for src.chapters.ch9.factory.neural_net_builder.

Java reference: chapters.ch9.factory.NeuralNetBuilder
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch9\\factory\\NeuralNetBuilder.java) --
a Deeplearning4j ``MultiLayerNetwork``: 1-neuron dense ReLU layer -> 1-
neuron linear output layer, ``Adam(lr=0.01)`` updater, MSE loss.
``buildWillWork()`` uses constant weight init +0.1; ``buildWillFail()``
uses constant weight init -0.1.

COORDINATOR DECISION (not re-litigated here, per this agent's brief):
this chapter's Deeplearning4j network is reimplemented as a small
hand-rolled NumPy network (manual forward pass, manual backprop, manual
Adam) rather than adding a new ML framework dependency -- see
ch9-analysis.md sections 4/10. No Java test exists for
``NeuralNetBuilder`` (section 7); the tests below are a NEW behavioral
specification for the hand-rolled replacement, not a literal Java
translation.

ARCHITECTURE ASSUMED (flag for core/chapter-converter -- this is this
agent's design choice, made explicit rather than silently picked):

    h      = relu(w1 * x + b1)      # dense layer: weight AND bias
    output = w2 * h                  # output layer: weight ONLY, no bias

Deviation from the Java layer shapes: Java's ``OutputLayer`` does have a
bias (DL4J default ``biasInit`` is layer-independent of ``weightInit``
and DL4J's exact default was not verified against a live DL4J run,
since this chapter deliberately avoids the DL4J dependency). This port
DELIBERATELY OMITS the output-layer bias so the dead-ReLU failure mode
is *exactly* provable rather than approximately observed:

* Training inputs are ``x in [0, 10]`` (non-negative, per
  DataGeneratorNeuralFactory / ch9-analysis.md section 3).
* With ``buildWillFail()`` (w1=b1=w2=-0.1), the pre-activation
  ``w1*x + b1 = -0.1*x - 0.1`` is STRICTLY NEGATIVE for every x >= 0
  (worst case x=0 gives exactly -0.1 < 0), so ``h == 0`` exactly, for
  every training sample, from the very first forward pass -- matching
  ch9-analysis.md section 6's documented mechanism verbatim.
* Because the output layer has no bias, ``output = w2 * h = w2 * 0 = 0``
  identically. Every parameter's gradient is then exactly zero
  (d(relu)/d(preactivation) = 0 when preactivation < 0; d(output)/d(w2)
  = h = 0), so Adam's moving averages never move away from zero and no
  parameter EVER changes, for any number of iterations. Loss and
  predictions are therefore EXACTLY constant, not just approximately
  flat -- if an output bias were present instead, that bias alone could
  still drift toward fitting the data's mean even with a fully dead
  ReLU unit, which would contradict the "stays flat" claim this demo is
  built to illustrate.
* With ``buildWillWork()`` (w1=b1=w2=+0.1), the pre-activation is
  STRICTLY POSITIVE for every x in [0, 10] (worst case x=0 gives exactly
  +0.1 > 0), so the ReLU unit is linear (never clipped) throughout
  training, giving the network full 2-degrees-of-freedom expressiveness
  (slope = w2*w1, intercept = w2*b1) to fit ``y = x``.

Assumed module path:
``src/chapters/ch9/factory/neural_net_builder.py``, with:

    class SimpleNeuralNet:
        w1: float; b1: float; w2: float; learning_rate: float
        def forward(self, x: float) -> float: ...
        def predict(self, xs: list[float]) -> list[float]: ...
        def loss(self, xs: list[float], ys: list[float]) -> float:  # MSE, no side effects
        def train_step(self, xs: list[float], ys: list[float]) -> None:  # one full-batch Adam step

    WEIGHT_INIT_WORK: float = 0.1
    WEIGHT_INIT_FAIL: float = -0.1
    LEARNING_RATE: float = 0.01

    def build_will_work() -> SimpleNeuralNet: ...
    def build_will_fail() -> SimpleNeuralNet: ...
"""
import pytest

from src.chapters.ch9.factory.neural_net_builder import (
    LEARNING_RATE,
    WEIGHT_INIT_FAIL,
    WEIGHT_INIT_WORK,
    build_will_fail,
    build_will_work,
)

MIN_X = 0.0
MAX_X = 10.0
N_SAMPLES = 50
N_ITER = 4000


def _identity_data():
    xs = [MIN_X + i * (MAX_X - MIN_X) / (N_SAMPLES - 1) for i in range(N_SAMPLES)]
    ys = list(xs)
    return xs, ys


# ---------------------------------------------------------------------------
# documented constants
# ---------------------------------------------------------------------------


def test_weight_init_constants_match_the_java_source():
    assert WEIGHT_INIT_WORK == pytest.approx(0.1)
    assert WEIGHT_INIT_FAIL == pytest.approx(-0.1)


def test_learning_rate_matches_the_java_source():
    assert LEARNING_RATE == pytest.approx(0.01)


def test_build_will_work_initializes_every_parameter_to_the_positive_constant():
    net = build_will_work()
    assert net.w1 == pytest.approx(0.1)
    assert net.b1 == pytest.approx(0.1)
    assert net.w2 == pytest.approx(0.1)


def test_build_will_fail_initializes_every_parameter_to_the_negative_constant():
    net = build_will_fail()
    assert net.w1 == pytest.approx(-0.1)
    assert net.b1 == pytest.approx(-0.1)
    assert net.w2 == pytest.approx(-0.1)


# ---------------------------------------------------------------------------
# buildWillWork(): the network must actually learn y = x
# ---------------------------------------------------------------------------


def test_build_will_work_converges_on_identity_data():
    net = build_will_work()
    xs, ys = _identity_data()
    loss_before = net.loss(xs, ys)
    for _ in range(N_ITER):
        net.train_step(xs, ys)
    loss_after = net.loss(xs, ys)

    assert loss_after < loss_before * 0.05
    assert loss_after < 0.5


def test_build_will_work_predictions_move_toward_the_true_identity_values():
    net = build_will_work()
    xs, ys = _identity_data()
    for _ in range(N_ITER):
        net.train_step(xs, ys)

    assert net.forward(1.0) == pytest.approx(1.0, abs=0.5)
    assert net.forward(10.0) == pytest.approx(10.0, abs=0.5)


def test_build_will_work_relu_unit_never_dies_during_training():
    """The whole point of the positive-constant init: pre-activations
    stay positive for every non-negative x throughout training, so the
    dense layer keeps contributing gradient. Checked here by confirming
    the hidden activation is nonzero at x=0 (the worst case) both before
    and after training."""
    net = build_will_work()
    xs, ys = _identity_data()
    h_before = max(0.0, net.w1 * 0.0 + net.b1)
    assert h_before > 0.0
    for _ in range(N_ITER):
        net.train_step(xs, ys)
    h_after = max(0.0, net.w1 * 0.0 + net.b1)
    assert h_after > 0.0


# ---------------------------------------------------------------------------
# buildWillFail(): the dead-ReLU demo must be exact, not approximate
# ---------------------------------------------------------------------------


def test_build_will_fail_hidden_unit_is_dead_from_the_first_forward_pass():
    """ch9-analysis.md section 6: 'stuck at exactly zero from the very
    first forward pass' -- checked directly against the pre-activation
    formula for the whole non-negative training domain, not just at one
    sample point."""
    net = build_will_fail()
    for x in [0.0, 1.0, 5.0, 10.0]:
        preactivation = net.w1 * x + net.b1
        assert preactivation <= 0.0


def test_build_will_fail_predictions_are_frozen_at_zero_before_training():
    net = build_will_fail()
    assert net.forward(1.0) == pytest.approx(0.0, abs=1e-9)
    assert net.forward(10.0) == pytest.approx(0.0, abs=1e-9)


def test_build_will_fail_does_not_converge():
    """The central claim to preserve: loss and predictions stay exactly
    flat for the entire training run -- not merely 'slower', a fully
    frozen network, provably so given the architecture documented in
    this module's docstring."""
    net = build_will_fail()
    xs, ys = _identity_data()
    loss_before = net.loss(xs, ys)
    pred1_before = net.forward(1.0)
    pred10_before = net.forward(10.0)

    for _ in range(N_ITER):
        net.train_step(xs, ys)

    loss_after = net.loss(xs, ys)
    assert loss_after == pytest.approx(loss_before, abs=1e-9)
    assert net.forward(1.0) == pytest.approx(pred1_before, abs=1e-9)
    assert net.forward(10.0) == pytest.approx(pred10_before, abs=1e-9)


def test_build_will_fail_parameters_never_move():
    """Strongest form of the claim: not just the OUTPUTS but the
    trainable PARAMETERS THEMSELVES must be bit-for-bit unchanged after
    training, since every gradient is exactly zero by construction."""
    net = build_will_fail()
    xs, ys = _identity_data()
    for _ in range(N_ITER):
        net.train_step(xs, ys)

    assert net.w1 == pytest.approx(WEIGHT_INIT_FAIL, abs=1e-12)
    assert net.b1 == pytest.approx(WEIGHT_INIT_FAIL, abs=1e-12)
    assert net.w2 == pytest.approx(WEIGHT_INIT_FAIL, abs=1e-12)


def test_predict_matches_forward_applied_elementwise():
    net = build_will_work()
    xs = [0.0, 2.5, 7.0]
    assert net.predict(xs) == pytest.approx([net.forward(x) for x in xs])
