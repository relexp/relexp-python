"""Simulates the ball forward with the paddle held STILL until it reaches
the bottom, used to compute the reduced ``(time_hit, delta_x)`` state.
Purely a ball-physics simulation -- the paddle is irrelevant here besides
being held still (any hit-vs-miss distinction for reward purposes is
irrelevant to this calculator, which only cares about the ball's
y-position reaching the bottom).
"""
from __future__ import annotations

from src.chapters.ch14.implem.pong.action_pong import ActionPong
from src.chapters.ch14.implem.pong_memory.ball_hit_floor_result import BallHitFloorResult


class BallHitFloorCalculator:
    def __init__(self, environment, settings):
        self.environment = environment
        self.settings = settings

    @staticmethod
    def of(environment, settings) -> "BallHitFloorCalculator":
        return BallHitFloorCalculator(environment, settings)

    def calculate(self, state) -> BallHitFloorResult:
        dt = self.settings.time_step()
        s = state.copy()
        time = 0.0
        is_bottom_reached = False
        while not is_bottom_reached:
            sr = self.environment.step(s, ActionPong.STILL)
            is_bottom_reached = sr.state_new.finite_state.is_ball_bottom
            s = sr.state_new
            time += dt
            if time > self.settings.max_time():
                raise ValueError(f"time={time} > max_time={self.settings.max_time()}")
        return BallHitFloorResult(time_hit=time, x_ball=s.pos_ball.x)
