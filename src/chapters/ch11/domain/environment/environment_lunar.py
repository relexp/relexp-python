"""1-D Newtonian lunar-lander physics: ``step`` clips the requested thrust
force to ``[force_min, force_max]`` (in kN), applies ``F = m*a + m*g`` to
get the net acceleration, and integrates speed then position over ``dt``.

Reward is ``reward_step`` unconditionally, plus ``reward_fail``/
``reward_success`` as two INDEPENDENT additive terms (not an if/elif) --
``is_fail`` can fire from flying too high regardless of landing speed, so
both terms are evaluated every step rather than short-circuited.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch11.domain.environment.lunar_parameters import LunarParameters
from src.chapters.ch11.domain.environment.state_lunar import StateLunar
from src.chapters.ch11.domain.environment.step_return_lunar import StepReturnLunar
from src.chapters.ch11.factory.lunar_env_params_factory import produce_default

KN_PER_N = 1.0 / 1000.0


def force_in_kilo_newton(force_newton: float) -> float:
    return force_newton * KN_PER_N


def force_in_newton(force_kilo_newton: float) -> float:
    return force_kilo_newton / KN_PER_N


@dataclass
class EnvironmentLunar:
    parameters: LunarParameters

    @staticmethod
    def create_default() -> "EnvironmentLunar":
        return EnvironmentLunar(produce_default())

    @staticmethod
    def of(ep: LunarParameters) -> "EnvironmentLunar":
        return EnvironmentLunar(ep)

    def step(self, state: StateLunar, action: float) -> StepReturnLunar:
        dt = self.parameters.dt
        speed0 = state.spd
        y0 = state.y
        acc = self.acceleration(action)
        speed = speed0 + acc * dt
        y = y0 + speed * dt
        state_new = StateLunar.of(y, speed)
        is_terminal = self._is_landed(y) or self._is_to_high_position(y)
        is_fail = (self._is_landed(y) and self._is_to_high_speed(speed)) or self._is_to_high_position(y)
        reward = self._calculate_reward(y, speed, is_fail)
        return StepReturnLunar.of(state_new, is_fail, is_terminal, reward)

    def acceleration(self, action: float) -> float:
        m = self.parameters.mass_lander
        force = self.parameters.clipped_force(action)
        return (force_in_newton(force) - m * self.parameters.g) / m

    def _is_landed(self, y: float) -> bool:
        return y < self.parameters.y_surface

    def _is_to_high_position(self, y: float) -> bool:
        return y > self.parameters.y_max

    def _is_to_high_speed(self, speed: float) -> bool:
        return abs(speed) > abs(self.parameters.spd_limit_crash)

    def _calculate_reward(self, y: float, speed: float, is_fail: bool) -> float:
        is_success = self._is_landed(y) and not self._is_to_high_speed(speed)
        reward_success = self.parameters.reward_success if is_success else 0.0
        reward_fail = self.parameters.reward_fail if is_fail else 0.0
        return self.parameters.reward_step + reward_fail + reward_success
