import pytest

from mcts_lab.environments.tictactoe import TicTacToeEnvironment


def test_initial_legal_actions_are_all_cells() -> None:
    environment = TicTacToeEnvironment()
    state = environment.initial_state()

    assert tuple(environment.legal_actions(state)) == tuple(range(9))


def test_transition_is_immutable_and_switches_player() -> None:
    environment = TicTacToeEnvironment()
    state = environment.initial_state()

    child = environment.next_state(state, 4)

    assert state.board[4] == "."
    assert state.turn == "X"
    assert child.board[4] == "X"
    assert child.turn == "O"


def test_occupied_cell_is_masked_and_rejected() -> None:
    environment = TicTacToeEnvironment()
    state = environment.next_state(environment.initial_state(), 4)

    assert 4 not in environment.legal_actions(state)
    with pytest.raises(ValueError, match="occupied"):
        environment.next_state(state, 4)


def test_terminal_value_uses_requested_perspective() -> None:
    environment = TicTacToeEnvironment()
    state = environment.parse_state("XXX/OO./...")

    assert environment.is_terminal(state)
    assert environment.winner(state) == "X"
    assert environment.terminal_value(state, "X") == 1.0
    assert environment.terminal_value(state, "O") == -1.0
    assert environment.legal_actions(state) == ()


@pytest.mark.parametrize(
    "text",
    [
        "XX.......",  # players did not alternate
        "XXXOOO...",  # both players win
        "short",
        "XQO/.../...",
    ],
)
def test_parse_rejects_invalid_positions(text: str) -> None:
    with pytest.raises(ValueError):
        TicTacToeEnvironment().parse_state(text)

