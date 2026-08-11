import pytest

from mcts_lab.core.search import MCTS, SearchConfig
from mcts_lab.environments.clinic_scheduling import (
    AppointmentRequest,
    ClinicAction,
    ClinicConfig,
    ClinicEnvironment,
    Clinician,
    Room,
)


@pytest.fixture
def environment() -> ClinicEnvironment:
    return ClinicEnvironment(
        ClinicConfig(
            slots=("08:00", "08:30", "09:00", "09:30"),
            clinicians=(Clinician("C1", "general"),),
            rooms=(Room("R1"),),
            requests=(
                AppointmentRequest("A", "general", 2, 0, 2, priority=2),
                AppointmentRequest("B", "general", 2, 0, 2, priority=5),
            ),
        )
    )


def test_legal_actions_enforce_specialty_room_and_time_capacity(environment: ClinicEnvironment) -> None:
    state = environment.initial_state()
    first = ClinicAction("schedule", "C1", "R1", 0)
    state = environment.next_state(state, first)

    actions = environment.legal_actions(state)

    assert ClinicAction("schedule", "C1", "R1", 0) not in actions
    assert ClinicAction("schedule", "C1", "R1", 1) not in actions
    assert ClinicAction("schedule", "C1", "R1", 2) in actions
    assert ClinicAction.defer() in actions


def test_illegal_overlap_is_rejected(environment: ClinicEnvironment) -> None:
    state = environment.next_state(environment.initial_state(), ClinicAction("schedule", "C1", "R1", 0))

    with pytest.raises(ValueError, match="illegal clinic action"):
        environment.next_state(state, ClinicAction("schedule", "C1", "R1", 1))


def test_greedy_baseline_completes_bounded_schedule(environment: ClinicEnvironment) -> None:
    state = environment.initial_state()
    while not environment.is_terminal(state):
        state = environment.next_state(state, environment.greedy_action(state))

    reward = environment.terminal_value(state, "scheduler")

    assert -1.0 <= reward <= 1.0
    assert len(environment.schedule_rows(state)) == 2


def test_single_agent_backup_does_not_flip_sign(environment: ClinicEnvironment) -> None:
    engine = MCTS(environment, SearchConfig(simulations=1))
    root = engine.set_root(environment.initial_state())
    action = ClinicAction.defer()
    child = engine._new_node(environment.next_state(root.state, action), parent=root, action_from_parent=action)
    root.children[action] = child

    engine._backpropagate(child, 0.25, None)

    assert child.mean_value == pytest.approx(0.25)
    assert root.mean_value == pytest.approx(0.25)


def test_mcts_builds_a_complete_valid_schedule(environment: ClinicEnvironment) -> None:
    state = environment.initial_state()
    engine = MCTS(environment, SearchConfig(simulations=200, random_seed=13))
    engine.set_root(state)
    while not environment.is_terminal(state):
        result = engine.search(state)
        assert result.action in environment.legal_actions(state)
        next_state = environment.next_state(state, result.action)
        engine.advance_root(result.action, next_state)
        state = next_state

    assert len(state.assignments) == len(environment.config.requests)
    assert -1.0 <= environment.terminal_value(state, "scheduler") <= 1.0

