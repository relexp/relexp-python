"""Trains the n-step actor-critic agent on the 1-D Lunar Lander, plots
training-progress curves and agent heat maps, evaluates the trained
agent's failure rate over many landings, and plots three fixed
single-episode simulations.

Run via: python -m run.ch11.runner_trainer_lunar_multi_step
"""
from __future__ import annotations

import dataclasses

import matplotlib.pyplot as plt

from src.chapters.ch11.domain.environment.start_state_suppliers import StartStateSupplierRandomAndClipped
from src.chapters.ch11.domain.trainer.trainer_lunar_multi_step import TrainerLunarMultiStep
from src.chapters.ch11.factory.dependency_factory import produce
from src.chapters.ch11.factory.lunar_env_params_factory import produce_default
from src.chapters.ch11.plotting.agent_evaluator import AgentEvaluator
from src.chapters.ch11.plotting.heat_maps_agent_plotter import plot_heat_maps
from src.chapters.ch11.plotting.lunar_trainer_plotter import plot_progress_measures

STEP_HORIZON = 5
N_EPISODES = 10_000
N_EVALS = 100

SIMULATION_START_POINTS = ((2.0, 1.0), (5.0, -1.0), (5.0, -4.0))


def main(step_horizon: int = STEP_HORIZON, n_episodes: int = N_EPISODES, n_evals: int = N_EVALS, show: bool = True):
    ep = produce_default()
    dependencies = produce(ep, step_horizon, n_episodes)
    trainer = TrainerLunarMultiStep.of(dependencies)
    trainer.train()

    progress_axes = plot_progress_measures(trainer.recorder)
    heat_axes = plot_heat_maps(dependencies)

    evaluation_supplier = StartStateSupplierRandomAndClipped.create(
        ep, (ep.y_max, ep.y_max), (-ep.spd_max, 0.0))
    evaluator = AgentEvaluator.of(dependencies, evaluation_supplier)
    fraction_fails = evaluator.fraction_fails(n_evals)

    sim_axes = []
    for start_height, start_spd in SIMULATION_START_POINTS:
        sim_supplier = StartStateSupplierRandomAndClipped.create(
            ep, (start_height, start_height), (start_spd, start_spd))
        sim_dependencies = dataclasses.replace(dependencies, start_state_supplier=sim_supplier)
        sim_axes.append(AgentEvaluator.of(sim_dependencies).plot_simulation())

    if show:
        plt.show()

    return trainer, progress_axes, heat_axes, fraction_fails, sim_axes


if __name__ == "__main__":
    main()
