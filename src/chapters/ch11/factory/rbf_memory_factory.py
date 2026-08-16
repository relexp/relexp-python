"""Builds the regular ``n_kernels_y`` x ``n_kernels_speed`` RBF kernel grid
shared (independently) by the actor's mean/log-std memories and the
critic's value memory -- every kernel uses the same two gammas.
"""
from __future__ import annotations

from src.chapters.ch11.domain.agent.agent_parameters_lunar import AgentParameters
from src.chapters.ch11.domain.environment.lunar_parameters import LunarParameters
from src.core.nextlevelrl.radial_basis.kernel import Kernel
from src.core.nextlevelrl.radial_basis.kernels import Kernels
from src.core.nextlevelrl.radial_basis.rbf_network import RbfNetwork


def create_memory_many_centers(p: AgentParameters, ep: LunarParameters, learning_rate: float) -> RbfNetwork:
    kernels = Kernels.empty()
    for y_norm in ep.y_space(p.n_kernels_y):
        for spd_norm in ep.spd_space(p.n_kernels_speed):
            kernels.add_kernel(Kernel.of_gammas([y_norm, spd_norm], list(p.gammas)))
    return RbfNetwork.of(kernels, learning_rate, n_dim=2)
