"""Hand-rolled NumPy dense feedforward network with manual backprop and an
Adam optimizer -- no torch/tensorflow/sklearn/jax dependency. Hidden layers
(if any) use ReLU; the output layer is always identity/linear, matching the
``OutputLayer(IDENTITY)`` + MSE convention this project's chapter-12 DQN and
neural-bandit networks both rely on.

``n_hidden_layers=0`` collapses the network to a single identity layer
(``predict`` is then a plain affine map of the input, no ReLU anywhere) --
this is a deliberately generic, general-purpose behavior of this core
module, independent of any chapter-specific "+1 implicit hidden layer"
convention a caller may need to apply on top.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_BETA1 = 0.9
_BETA2 = 0.999
_EPS = 1e-8


@dataclass
class DenseNetwork:
    n_inputs: int
    n_outputs: int
    n_hidden_layers: int = 0
    n_hidden_units: int = 0
    seed: int | None = None

    _weights: list[np.ndarray] = field(init=False, repr=False)
    _biases: list[np.ndarray] = field(init=False, repr=False)
    _m_weights: list[np.ndarray] = field(init=False, repr=False)
    _v_weights: list[np.ndarray] = field(init=False, repr=False)
    _m_biases: list[np.ndarray] = field(init=False, repr=False)
    _v_biases: list[np.ndarray] = field(init=False, repr=False)
    _adam_t: int = field(init=False, default=0, repr=False)
    _last_loss: float = field(init=False, default=0.0, repr=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        layer_sizes = self._layer_sizes()
        self._weights = []
        self._biases = []
        n_layers = len(layer_sizes) - 1
        for i in range(n_layers):
            fan_in, fan_out = layer_sizes[i], layer_sizes[i + 1]
            is_hidden = i < n_layers - 1
            scale = np.sqrt(2.0 / fan_in) if is_hidden else np.sqrt(1.0 / fan_in)
            self._weights.append(rng.standard_normal((fan_in, fan_out)) * scale)
            self._biases.append(np.zeros(fan_out))
        self._m_weights = [np.zeros_like(w) for w in self._weights]
        self._v_weights = [np.zeros_like(w) for w in self._weights]
        self._m_biases = [np.zeros_like(b) for b in self._biases]
        self._v_biases = [np.zeros_like(b) for b in self._biases]

    @staticmethod
    def of(
        n_inputs: int,
        n_outputs: int,
        n_hidden_layers: int = 0,
        n_hidden_units: int = 0,
        seed: int | None = None,
    ) -> "DenseNetwork":
        return DenseNetwork(
            n_inputs=n_inputs,
            n_outputs=n_outputs,
            n_hidden_layers=n_hidden_layers,
            n_hidden_units=n_hidden_units,
            seed=seed,
        )

    def _layer_sizes(self) -> list[int]:
        return [self.n_inputs] + [self.n_hidden_units] * self.n_hidden_layers + [self.n_outputs]

    def _forward(self, x: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        """Returns (output, activations, pre_activations). ``activations``
        has length n_layers+1 (activations[0] == x); ``pre_activations`` has
        length n_layers (the z values, before the layer's own activation)."""
        activations = [x]
        pre_activations = []
        n_layers = len(self._weights)
        a = x
        for i in range(n_layers):
            z = a @ self._weights[i] + self._biases[i]
            pre_activations.append(z)
            is_output = i == n_layers - 1
            a = z if is_output else np.maximum(z, 0.0)
            activations.append(a)
        return a, activations, pre_activations

    def predict(self, inputs: list[list[float]]) -> list[list[float]]:
        x = np.asarray(inputs, dtype=float)
        output, _, _ = self._forward(x)
        return output.tolist()

    def fit(self, inputs: list[list[float]], targets: list[list[float]], lr: float) -> None:
        x = np.asarray(inputs, dtype=float)
        y = np.asarray(targets, dtype=float)
        n_rows = x.shape[0]
        n_elements = n_rows * self.n_outputs

        output, activations, pre_activations = self._forward(x)
        self._last_loss = float(np.mean((output - y) ** 2))

        n_layers = len(self._weights)
        delta = 2.0 * (output - y) / n_elements
        grad_weights = [None] * n_layers
        grad_biases = [None] * n_layers
        for i in reversed(range(n_layers)):
            a_prev = activations[i]
            grad_weights[i] = a_prev.T @ delta
            grad_biases[i] = delta.sum(axis=0)
            if i > 0:
                delta = (delta @ self._weights[i].T) * (pre_activations[i - 1] > 0.0)

        self._adam_t += 1
        for i in range(n_layers):
            self._weights[i] = self._adam_step(
                self._weights[i], grad_weights[i], self._m_weights[i], self._v_weights[i], lr
            )
            self._biases[i] = self._adam_step(
                self._biases[i], grad_biases[i], self._m_biases[i], self._v_biases[i], lr
            )

    def _adam_step(
        self, param: np.ndarray, grad: np.ndarray, m: np.ndarray, v: np.ndarray, lr: float
    ) -> np.ndarray:
        m[:] = _BETA1 * m + (1.0 - _BETA1) * grad
        v[:] = _BETA2 * v + (1.0 - _BETA2) * grad**2
        m_hat = m / (1.0 - _BETA1**self._adam_t)
        v_hat = v / (1.0 - _BETA2**self._adam_t)
        return param - lr * m_hat / (np.sqrt(v_hat) + _EPS)

    def loss(self) -> float:
        return self._last_loss

    def copy(self, other: "DenseNetwork") -> None:
        self._weights = [w.copy() for w in other._weights]
        self._biases = [b.copy() for b in other._biases]
        self._m_weights = [m.copy() for m in other._m_weights]
        self._v_weights = [v.copy() for v in other._v_weights]
        self._m_biases = [m.copy() for m in other._m_biases]
        self._v_biases = [v.copy() for v in other._v_biases]
        self._adam_t = other._adam_t
        self._last_loss = other._last_loss
