"""The fitted "long memory" value estimator: an RBF network (reused from
``core.nextlevelrl.radial_basis``) over the reduced ``(time_hit, delta_x)``
state, on a regular ``n x n`` grid of kernels.

DECISION (ch14-conversion-notes.md): Java's ``LongMemory`` interface has
two ``fit`` overloads with genuinely different behavior -- ``fit(data)``
(1-arg, the ONLY one any production call site actually uses) always fits
exactly 1 epoch; ``fit(data, nFits)`` (2-arg) ignores its own ``nFits``
argument and instead always uses ``memory_settings.n_epochs``. Both are
folded into one method here via an optional ``n_fits`` parameter: omitting
it reproduces the 1-arg call (literal 1 epoch); passing any value
reproduces the 2-arg call (the passed value is ignored, per Java).
"""
from __future__ import annotations

from typing import Optional

from src.chapters.ch14.domain.settings.memory_settings import MemorySettings
from src.chapters.ch14.implem.pong.pong_settings import PongSettings
from src.chapters.ch14.implem.pong.state_long_pong import StateLongPong
from src.chapters.ch14.implem.pong_memory.state_adapter_pong import as_input_arr
from src.core.gadget.training.train_data import TrainData
from src.core.nextlevelrl.radial_basis.kernel import Kernel
from src.core.nextlevelrl.radial_basis.kernels import Kernels
from src.core.nextlevelrl.radial_basis.rbf_network import RbfNetwork

N_DIM = 2


class LongMemoryRbf:
    def __init__(self, memory: RbfNetwork, memory_settings: MemorySettings, env_settings: PongSettings):
        self.memory = memory
        self.memory_settings = memory_settings
        self.env_settings = env_settings

    @staticmethod
    def of(memory_settings: MemorySettings, env_settings: PongSettings) -> "LongMemoryRbf":
        memory = _create_memory_many_centers(memory_settings, env_settings)
        return LongMemoryRbf(memory, memory_settings, env_settings)

    def read(self, state: StateLongPong) -> float:
        return self.memory.out_put(as_input_arr(state))

    def write(self, state: StateLongPong, value: float) -> None:
        raise NotImplementedError

    def fit(self, data: TrainData, n_fits: Optional[int] = None) -> None:
        epochs = 1 if n_fits is None else self.memory_settings.n_epochs
        self.memory.fit(data, epochs)

    def read_xy(self, time_hit: float, delta_x: float) -> float:
        """Not clean to expose but simplifies testing (mirrors Java's
        equivalent 2-arg convenience overload of ``read``)."""
        return self.memory.out_put(as_input_arr(StateLongPong.of(time_hit, delta_x)))


def _create_memory_many_centers(memory_settings: MemorySettings, env_settings: PongSettings) -> RbfNetwork:
    kernels = Kernels.empty()
    nk = memory_settings.n_kernels_per_dimension
    sigma_time_hit = memory_settings.get_sigma_time_hit(env_settings)
    sigma_delta_x = memory_settings.get_sigma_delta_x(env_settings)
    gammas = [_gamma(sigma_time_hit), _gamma(sigma_delta_x)]
    for t_hit in env_settings.time_max_hit_space(nk):
        for dx in env_settings.delta_x_space(nk):
            kernels.add_kernel(Kernel.of_gammas([t_hit, dx], gammas))
    return RbfNetwork.of(kernels, memory_settings.learning_rate, N_DIM)


def _gamma(sigma: float) -> float:
    return 1.0 / (2.0 * sigma * sigma)
