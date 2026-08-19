"""The complete (Markovian) Pong state: ball position/velocity, paddle
position, ball heading angle, how long the paddle has been idle, and the
last-computed ``FiniteState``.

Frozen (immutable) by design -- ``new_pos_ball``/``new_x_pos_paddle`` are
pure Euler-step helpers that return a NEW ``PosXy`` rather than mutating
``self``, so ``EnvironmentPong.step`` never needs to (and must not) mutate
its input state.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar, Optional, Union

from src.chapters.ch14.implem.pong.action_pong import ActionPong
from src.chapters.ch14.implem.pong.finite_state import FiniteState
from src.chapters.ch14.implem.pong.pos_xy import PosXy
from src.chapters.ch14.implem.pong.velocity_xy import VelocityXy


@dataclass(frozen=True)
class StatePong:
    PADDLE_Y: ClassVar[float] = 0.0

    pos_ball: PosXy
    vel_ball: VelocityXy
    pos_paddle: PosXy
    heading_angle: float
    time_still: float
    finite_state: FiniteState = field(default_factory=FiniteState.empty)

    @staticmethod
    def of(
            pos_ball: PosXy,
            arg2: Union[VelocityXy, float],
            arg3: Union[float, None] = None,
            arg4: Union[float, None] = None,
            arg5: Optional[float] = None,
    ) -> "StatePong":
        """Mirrors Java's two ``StatePong.of`` overloads via argument-type
        dispatch: ``of(pos_ball, pos_paddle_x, heading_angle, t_still)``
        (velocity defaults to zero) or
        ``of(pos_ball, velocity_ball, pos_paddle_x, heading_angle, t_still)``.
        """
        if isinstance(arg2, VelocityXy):
            velocity_ball = arg2
            pos_paddle_x = arg3
            heading_angle = arg4
            t_still = arg5
        else:
            velocity_ball = VelocityXy.zero()
            pos_paddle_x = arg2
            heading_angle = arg3
            t_still = arg4
        return StatePong(
            pos_ball=pos_ball,
            vel_ball=velocity_ball,
            pos_paddle=PosXy.of(pos_paddle_x, StatePong.PADDLE_Y),
            heading_angle=heading_angle,
            time_still=t_still,
            finite_state=FiniteState.empty(),
        )

    @staticmethod
    def empty() -> "StatePong":
        return StatePong(PosXy.zero(), VelocityXy.zero(), PosXy.zero(), 0.0, 0.0, FiniteState.empty())

    def new_pos_ball(self, vel_ball: VelocityXy, time_step: float) -> PosXy:
        return PosXy(self.pos_ball.x + vel_ball.x * time_step, self.pos_ball.y + vel_ball.y * time_step)

    def new_x_pos_paddle(self, action: ActionPong, time_step: float) -> PosXy:
        return PosXy.of(self.pos_paddle.x + action.vel_paddle_x() * time_step, self.pos_paddle.y)

    def is_ok_pos_ball_and_paddle(self, settings) -> bool:
        return (
                not self.pos_ball.is_x_exceeds(settings.x_max())
                and not self.pos_ball.y_exceeds(settings.y_max())
                and not self.pos_paddle.is_x_exceeds(settings.x_max_minus_half_paddle())
        )

    def copy(self) -> "StatePong":
        return StatePong(self.pos_ball, self.vel_ball, self.pos_paddle, self.heading_angle,
                          self.time_still, self.finite_state)
