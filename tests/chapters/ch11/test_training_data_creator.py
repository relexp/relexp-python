"""Tests for chapters.ch11's ``TrainingDataCreator`` -- turns one step's
``MultiStepResult`` into the ``(dataCritic, dataMean, dataStd)`` error
triples used to fit the critic and actor.

Java reference: chapters.ch11.domain.trainer.multisteps.TrainingDataCreator
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch11\\domain\\trainer\\multisteps\\TrainingDataCreator.java).
No direct Java test exists for this class (ch11-analysis.md section 7) --
added per CLAUDE.md/this agent's spec.

*** THIS FILE ENCODES THE INTENTIONAL "CRITIC FIT ERROR = CLIPPED
ADVANTAGE" DESIGN (ch11-analysis.md sections 6/10, explicitly called out
as something NOT to "fix") ***: ``TrainingDataCreator.create`` builds the
critic's ``TrainDataErr`` from ``adv = agentParameters.clipAdvantage(
msr.advantageAtStep(step))`` -- a value already baked into the
``MultiStepResult`` at GENERATION time (before any of that episode's
steps were fitted) -- rather than a value recomputed as
``value_target - agent.read_critic(state)`` using whatever the critic
currently reads. Because ``TrainerLunarMultiStep`` fits steps
INCREMENTALLY within an episode (each step's fit changes the critic
before the next step is processed, per ch11-analysis.md section 6's
"update ordering"), these two quantities can genuinely diverge partway
through an episode -- the correct/intended behavior is to keep using the
stale, precomputed advantage regardless. The tests below prove
``TrainingDataCreator`` does NOT re-read the critic when building the
critic's error, by fitting the critic in between two calls to ``create()``
for the identical step and confirming the resulting error is unchanged.

Assumed module path: ``src/chapters/ch11/domain/trainer/training_data_creator.py``
(``TrainingDataCreator.of(dependencies).create(results: list[MultiStepResult],
step: int) -> DataContainer``, ``DataContainer(data_critic, data_mean,
data_std)`` each a ``TrainDataErr``).
"""
import pytest

from src.chapters.ch11.domain.agent.agent_lunar import AgentLunar
from src.chapters.ch11.domain.environment.environment_lunar import EnvironmentLunar
from src.chapters.ch11.domain.environment.radial_basis_adapter import as_input
from src.chapters.ch11.domain.environment.start_state_suppliers import (
    StartStateSupplierRandomHeightZeroSpeed,
)
from src.chapters.ch11.domain.environment.state_lunar import StateLunar
from src.chapters.ch11.domain.environment.step_return_lunar import StepReturnLunar
from src.chapters.ch11.domain.trainer.multi_step_result import MultiStepResult
from src.chapters.ch11.domain.trainer.trainer_dependencies_lunar import TrainerDependencies
from src.chapters.ch11.domain.trainer.training_data_creator import TrainingDataCreator
from src.chapters.ch11.factory.lunar_agent_params_factory import new_default as new_default_agent_params
from src.chapters.ch11.factory.lunar_env_params_factory import produce_default as produce_default_env
from src.chapters.ch11.factory.trainer_params_factory import new_default as new_default_trainer_params
from src.core.gadget.training.train_data_err import TrainDataErr


@pytest.fixture
def setup():
    ep = produce_default_env()
    ap = new_default_agent_params(ep)
    tp = new_default_trainer_params()
    agent = AgentLunar.zero_weights(ap, tp, ep)
    dependencies = TrainerDependencies(
        agent=agent,
        environment=EnvironmentLunar.create_default(),
        trainer_parameters=tp,
        start_state_supplier=StartStateSupplierRandomHeightZeroSpeed.create(ep),
    )
    return dependencies, ap, agent


def _make_result(state, action, advantage, value_target=0.0):
    return MultiStepResult(
        step_return=StepReturnLunar.of_not_fail(state, False, 0.0),
        state=state,
        action=action,
        sum_rewards=0.0,
        state_future=None,
        value_target=value_target,
        advantage=advantage,
        td_error=0.0,
    )


def test_critic_error_is_the_clipped_advantage_exactly(setup):
    dependencies, ap, _agent = setup
    state = StateLunar.of(2.0, 0.0)
    huge_advantage = ap.adv_max * 100  # far outside the clip bound -- clipping must engage
    result = _make_result(state, action=0.5, advantage=huge_advantage)

    data = TrainingDataCreator.of(dependencies).create([result], 0)

    assert data.data_critic.errors()[0] == pytest.approx(ap.adv_max)
    assert data.data_critic.inputs()[0] == pytest.approx(as_input(state))


def test_critic_error_matches_raw_advantage_when_within_clip_bounds(setup):
    dependencies, ap, _agent = setup
    state = StateLunar.of(2.0, 0.0)
    small_advantage = ap.adv_max / 2
    result = _make_result(state, action=0.5, advantage=small_advantage)

    data = TrainingDataCreator.of(dependencies).create([result], 0)

    assert data.data_critic.errors()[0] == pytest.approx(small_advantage)


def test_critic_error_is_unaffected_by_an_intervening_critic_fit(setup):
    """The core intentional-behavior test: fitting the critic in between
    two identical `create()` calls for the same precomputed result must
    NOT change the resulting critic error -- proving the error is the
    stale, precomputed advantage, never a fresh `value_target -
    read_critic(state)` recomputation."""
    dependencies, ap, agent = setup
    state = StateLunar.of(2.0, 0.0)
    result = _make_result(state, action=0.5, advantage=2.0, value_target=5.0)
    creator = TrainingDataCreator.of(dependencies)

    error_before = creator.create([result], 0).data_critic.errors()[0]

    # Perturb the critic substantially AT THE SAME STATE.
    for _ in range(50):
        fit_data = TrainDataErr.empty()
        fit_data.add_list_in(as_input(state), 100.0)
        agent.fit_critic(fit_data)
    assert agent.read_critic(state) != pytest.approx(0.0)  # sanity: the critic really did move

    error_after = creator.create([result], 0).data_critic.errors()[0]

    assert error_after == pytest.approx(error_before)
    assert error_after == pytest.approx(ap.clip_advantage(2.0))


def test_actor_mean_and_std_errors_are_clipped_gradient_times_clipped_advantage(setup):
    dependencies, ap, agent = setup
    state = StateLunar.of(1.0, 0.0)
    action = 0.3
    advantage = ap.adv_max / 2  # within bounds, no clipping needed for this check
    result = _make_result(state, action=action, advantage=advantage)

    data = TrainingDataCreator.of(dependencies).create([result], 0)

    grad = agent.gradient_mean_and_log_std(state, action)
    grad_clipped = grad.clip(ap.grad_mean_max, ap.grad_std_max)

    assert data.data_mean.errors()[0] == pytest.approx(grad_clipped.mean * advantage)
    assert data.data_std.errors()[0] == pytest.approx(grad_clipped.std * advantage)
