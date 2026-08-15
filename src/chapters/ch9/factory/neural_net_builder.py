"""A minimal 1-hidden-neuron ReLU network (``h = relu(w1*x + b1)``,
``output = w2*h``), trained by full-batch Adam, hand-rolled in plain
Python in place of chapter 9's Deeplearning4j network (see
ch9-conversion-notes.md for the rationale: no new ML dependency).

The output layer deliberately has NO bias: with a negative-constant
weight init, this makes every trainable parameter's gradient exactly
zero once the hidden ReLU unit is dead, so ``build_will_fail()``'s demo
freezes training bit-exactly rather than merely approximately.
"""
from __future__ import annotations

from dataclasses import dataclass, field

WEIGHT_INIT_WORK = 0.1
WEIGHT_INIT_FAIL = -0.1
LEARNING_RATE = 0.01

_BETA1 = 0.9
_BETA2 = 0.999
_ADAM_EPS = 1e-8


@dataclass
class SimpleNeuralNet:
    w1: float
    b1: float
    w2: float
    learning_rate: float = LEARNING_RATE
    _m: dict = field(default_factory=lambda: {"w1": 0.0, "b1": 0.0, "w2": 0.0}, repr=False)
    _v: dict = field(default_factory=lambda: {"w1": 0.0, "b1": 0.0, "w2": 0.0}, repr=False)
    _t: int = field(default=0, repr=False)

    def forward(self, x: float) -> float:
        h = max(0.0, self.w1 * x + self.b1)
        return self.w2 * h

    def predict(self, xs: list[float]) -> list[float]:
        return [self.forward(x) for x in xs]

    def loss(self, xs: list[float], ys: list[float]) -> float:
        preds = self.predict(xs)
        return sum((p - y) ** 2 for p, y in zip(preds, ys)) / len(xs)

    def train_step(self, xs: list[float], ys: list[float]) -> None:
        n = len(xs)
        preacts = [self.w1 * x + self.b1 for x in xs]
        hs = [max(0.0, p) for p in preacts]
        outs = [self.w2 * h for h in hs]

        grad_out = [2.0 * (o - y) / n for o, y in zip(outs, ys)]
        grad_w2 = sum(g * h for g, h in zip(grad_out, hs))
        relu_deriv = [1.0 if p > 0.0 else 0.0 for p in preacts]
        grad_preact = [g * self.w2 * rd for g, rd in zip(grad_out, relu_deriv)]
        grad_w1 = sum(gp * x for gp, x in zip(grad_preact, xs))
        grad_b1 = sum(grad_preact)

        self._t += 1
        self.w1 = self._adam_update("w1", self.w1, grad_w1)
        self.b1 = self._adam_update("b1", self.b1, grad_b1)
        self.w2 = self._adam_update("w2", self.w2, grad_w2)

    def _adam_update(self, name: str, value: float, gradient: float) -> float:
        m = _BETA1 * self._m[name] + (1 - _BETA1) * gradient
        v = _BETA2 * self._v[name] + (1 - _BETA2) * gradient * gradient
        self._m[name] = m
        self._v[name] = v
        m_hat = m / (1 - _BETA1 ** self._t)
        v_hat = v / (1 - _BETA2 ** self._t)
        return value - self.learning_rate * m_hat / (v_hat ** 0.5 + _ADAM_EPS)


def build_will_work() -> SimpleNeuralNet:
    return SimpleNeuralNet(w1=WEIGHT_INIT_WORK, b1=WEIGHT_INIT_WORK, w2=WEIGHT_INIT_WORK)


def build_will_fail() -> SimpleNeuralNet:
    return SimpleNeuralNet(w1=WEIGHT_INIT_FAIL, b1=WEIGHT_INIT_FAIL, w2=WEIGHT_INIT_FAIL)
