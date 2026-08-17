"""Generic tests for the NEW ``src.core.nextlevelrl.neural.dense_network``
module -- a hand-rolled NumPy dense feedforward network with manual
backprop and an Adam optimizer, added as the chapter-12 replacement for
Java's DL4J ``MultiLayerNetwork`` (see ``claude/translation/ch12-analysis.md``
section 4/10: no neural-net library is a project dependency, so this
mirrors the project's existing from-scratch style, e.g.
``src/core/nextlevelrl/radial_basis/rbf_network.py``).

This module has NO Java-side test (there is no equivalent Java class --
DL4J is a library). These tests instead pin down the assumed GENERIC
interface directly, independent of chapter 12's specific usage (which is
covered separately by ``tests/chapters/ch12/test_agent_pendulum.py`` /
``test_agent_memory_fitting.py``). core-converter should implement
``DenseNetwork`` to satisfy this interface; if a different shape is
chosen, this file (and the chapter-12 tests that build on it) need to be
updated together.

ASSUMED INTERFACE (``src/core/nextlevelrl/neural/dense_network.py``)::

    @dataclass
    class DenseNetwork:
        n_inputs: int
        n_outputs: int
        n_hidden_layers: int = 0     # 0 = pure affine input->output, no ReLU anywhere
        n_hidden_units: int = 0      # width of EVERY hidden layer, ignored if n_hidden_layers == 0
        seed: int | None = None      # controls weight/bias initialization only

        @staticmethod
        def of(n_inputs: int, n_outputs: int, n_hidden_layers: int = 0,
               n_hidden_units: int = 0, seed: int | None = None) -> "DenseNetwork": ...

        def predict(self, inputs: list[list[float]]) -> list[list[float]]:
            '''Batch forward pass. len(inputs) rows in, same number of rows
            out, each row of length n_outputs. Hidden layers (if any) use
            ReLU; the output layer is always identity (linear) -- MATCHES
            DL4J's OutputLayer(IDENTITY) + MSE convention used throughout
            ch12 (bandit AND pendulum networks).'''

        def fit(self, inputs: list[list[float]], targets: list[list[float]], lr: float) -> None:
            '''EXACTLY one Adam gradient step over the full batch given
            (matching DL4J's one-fit()-call == one-epoch default, no
            internal mini-batching or multi-epoch looping). MSE loss,
            averaged over rows and output dims. Adam's beta1/beta2/eps use
            fixed internal defaults (0.9/0.999/1e-8); only the step size
            `lr` is caller-controlled, consistent with Java's
            model.setLearningRate(lr) called fresh before every fit().'''

        def loss(self) -> float:
            '''MSE loss computed during the most recently completed fit()
            call (the forward pass BEFORE that call's parameter update --
            matches DL4J's model.score() semantics, read right after
            fit()).'''

        def copy(self, other: "DenseNetwork") -> None:
            '''In place: self's parameters become an INDEPENDENT copy of
            other's parameters (self <- other), matching the Java
            convention `target.copy(live)` == "target becomes a copy of
            live". After copy(), mutating either network's parameters
            (e.g. via fit()) must not affect the other.'''

A 0-hidden-layer network is plain linear regression (fit via Adam instead
of closed-form) -- the only architecture any shipped ch12 runner or test
actually constructs (``## 4``/``## 10`` of the analysis: every factory
method uses ``nHiddenLayers=0``). Hidden-layer support (``n_hidden_layers
>= 1``) is exercised generically here (backprop-through-ReLU correctness)
even though no chapter-12 runner currently uses it, per the analysis's
"no Java ground truth above 0 hidden layers, but worth testing backprop
in general" note.
"""
from __future__ import annotations

import pytest

from src.core.nextlevelrl.neural.dense_network import DenseNetwork


def _flatten(rows: list[list[float]]) -> list[float]:
    """The installed pytest version's ``approx()`` does not support nested
    list-of-list structures (raises ``TypeError: does not support nested
    data structures``, verified against pytest 9.1.1) -- flatten before
    comparing so tests exercise the intended row/column values rather than
    failing on an unrelated pytest API limitation."""
    return [value for row in rows for value in row]

# ---------------------------------------------------------------------------
# Shape / basic construction
# ---------------------------------------------------------------------------


def test_predict_output_shape_matches_batch_size_and_n_outputs():
    net = DenseNetwork.of(n_inputs=3, n_outputs=2, n_hidden_layers=1, n_hidden_units=5, seed=0)
    inputs = [[0.1, 0.2, 0.3], [1.0, -1.0, 0.5], [0.0, 0.0, 0.0]]
    outputs = net.predict(inputs)
    assert len(outputs) == 3
    assert all(len(row) == 2 for row in outputs)


def test_predict_is_deterministic_for_a_fixed_seed_without_fitting():
    net_a = DenseNetwork.of(n_inputs=2, n_outputs=1, n_hidden_layers=1, n_hidden_units=4, seed=7)
    net_b = DenseNetwork.of(n_inputs=2, n_outputs=1, n_hidden_layers=1, n_hidden_units=4, seed=7)
    inputs = [[0.3, -0.2], [1.0, 1.0]]
    assert _flatten(net_a.predict(inputs)) == pytest.approx(_flatten(net_b.predict(inputs)))


# ---------------------------------------------------------------------------
# n_hidden_layers == 0 -> pure linear regression, no ReLU anywhere
# ---------------------------------------------------------------------------


def test_zero_hidden_layers_predict_is_affine_in_the_input():
    """No ReLU anywhere means predict() must be an affine map: predicting
    at a convex combination of two inputs must equal the same convex
    combination of the two individual predictions."""
    net = DenseNetwork.of(n_inputs=2, n_outputs=1, n_hidden_layers=0, seed=3)
    x1, x2 = [1.0, -2.0], [-3.0, 4.0]
    t = 0.37
    mixed = [t * a + (1 - t) * b for a, b in zip(x1, x2)]

    y1 = net.predict([x1])[0][0]
    y2 = net.predict([x2])[0][0]
    y_mixed = net.predict([mixed])[0][0]

    assert y_mixed == pytest.approx(t * y1 + (1 - t) * y2, abs=1e-6)


def test_zero_hidden_layers_fits_a_known_linear_function():
    """y = 3*x1 - 2*x2 + 5, i.e. plain linear regression with an Adam
    optimizer instead of a closed-form solve -- loose tolerance since
    convergence quality depends on the exact Adam implementation/LR
    schedule, matching the loose-tolerance style used throughout this
    project's other from-scratch fitters (e.g. TestAgentMemoryFitting's
    TOL=2)."""
    xs = [[x1, x2] for x1 in range(-3, 4) for x2 in range(-3, 4)]
    ys = [[3 * x1 - 2 * x2 + 5] for x1, x2 in xs]

    net = DenseNetwork.of(n_inputs=2, n_outputs=1, n_hidden_layers=0, seed=1)
    for _ in range(2000):
        net.fit(xs, ys, lr=0.01)

    predictions = [row[0] for row in net.predict(xs)]
    targets = [row[0] for row in ys]
    max_abs_error = max(abs(p - t) for p, t in zip(predictions, targets))
    assert max_abs_error < 1.0


# ---------------------------------------------------------------------------
# Backprop reduces loss over iterations (generic, hidden-layer path)
# ---------------------------------------------------------------------------


def test_backprop_reduces_loss_over_iterations():
    xs = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    ys = [[0.0], [1.0], [1.0], [0.0]]  # XOR -- not linearly separable
    net = DenseNetwork.of(n_inputs=2, n_outputs=1, n_hidden_layers=1, n_hidden_units=8, seed=2)

    net.fit(xs, ys, lr=0.05)
    loss_after_one_step = net.loss()

    for _ in range(1999):
        net.fit(xs, ys, lr=0.05)
    loss_after_many_steps = net.loss()

    assert loss_after_many_steps < loss_after_one_step


def test_hidden_layer_can_fit_xor_which_a_purely_linear_network_cannot():
    xs = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    ys = [[0.0], [1.0], [1.0], [0.0]]

    linear_net = DenseNetwork.of(n_inputs=2, n_outputs=1, n_hidden_layers=0, seed=4)
    hidden_net = DenseNetwork.of(n_inputs=2, n_outputs=1, n_hidden_layers=1, n_hidden_units=8, seed=4)
    for _ in range(3000):
        linear_net.fit(xs, ys, lr=0.05)
        hidden_net.fit(xs, ys, lr=0.05)

    linear_preds = [row[0] for row in linear_net.predict(xs)]
    hidden_preds = [row[0] for row in hidden_net.predict(xs)]
    linear_max_error = max(abs(p - t[0]) for p, t in zip(linear_preds, ys))
    hidden_max_error = max(abs(p - t[0]) for p, t in zip(hidden_preds, ys))

    assert hidden_max_error < 0.25
    assert hidden_max_error < linear_max_error


# ---------------------------------------------------------------------------
# fit() performs exactly one gradient step per call
# ---------------------------------------------------------------------------


def test_fit_is_a_single_step_not_an_internal_full_training_loop():
    """A single fit() call at a small learning rate must NOT already
    converge the network -- if fit() secretly looped to convergence
    internally, one call would already drive the loss near zero."""
    xs = [[1.0, 2.0], [2.0, -1.0], [-1.0, -1.0], [0.5, 0.5]]
    ys = [[10.0], [-5.0], [3.0], [1.0]]
    net = DenseNetwork.of(n_inputs=2, n_outputs=1, n_hidden_layers=1, n_hidden_units=6, seed=5)

    net.fit(xs, ys, lr=0.01)
    loss_after_one_call = net.loss()

    for _ in range(500):
        net.fit(xs, ys, lr=0.01)
    loss_after_many_calls = net.loss()

    assert loss_after_many_calls < loss_after_one_call * 0.5


# ---------------------------------------------------------------------------
# copy() -- full-parameter clone, independent afterwards
# ---------------------------------------------------------------------------


def test_copy_makes_predictions_match():
    source = DenseNetwork.of(n_inputs=2, n_outputs=2, n_hidden_layers=1, n_hidden_units=4, seed=10)
    target = DenseNetwork.of(n_inputs=2, n_outputs=2, n_hidden_layers=1, n_hidden_units=4, seed=99)
    probe = [[0.2, -0.4], [1.0, 1.0]]

    # Different seeds -> different params -> different predictions.
    assert _flatten(target.predict(probe)) != pytest.approx(_flatten(source.predict(probe)))

    target.copy(source)
    assert _flatten(target.predict(probe)) == pytest.approx(_flatten(source.predict(probe)))


def test_copy_is_a_deep_copy_not_a_shared_reference():
    """After copy(), further fitting ONE of the two networks must not
    change the other's predictions -- this is exactly what backs the
    live/target-network split in AgentPendulum (copyParamsToTargetNet /
    copyParamsFromTargetNet)."""
    source = DenseNetwork.of(n_inputs=2, n_outputs=1, n_hidden_layers=1, n_hidden_units=4, seed=11)
    target = DenseNetwork.of(n_inputs=2, n_outputs=1, n_hidden_layers=1, n_hidden_units=4, seed=22)
    target.copy(source)

    probe = [[0.5, -0.5]]
    target_prediction_before = target.predict(probe)

    xs = [[1.0, 1.0], [-1.0, -1.0]]
    ys = [[5.0], [-5.0]]
    for _ in range(50):
        source.fit(xs, ys, lr=0.05)

    assert _flatten(target.predict(probe)) == pytest.approx(_flatten(target_prediction_before))
