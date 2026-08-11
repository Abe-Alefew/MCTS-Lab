from math import isinf

import pytest

from mcts_lab.core.node import Node
from mcts_lab.core.search import MCTS, SearchConfig
from mcts_lab.environments.tictactoe import TicTacToeEnvironment


def test_unvisited_node_has_infinite_uct_priority() -> None:
    child = Node(state=None, state_key="child", player_to_move="O")

    assert isinf(child.uct_score(10, 2**0.5, zero_sum=True))


def test_uct_converts_child_value_to_parent_perspective() -> None:
    child = Node(state=None, state_key="child", player_to_move="O", visits=10, value_sum=-6.0)

    assert child.exploitation_for_parent(zero_sum=True) == pytest.approx(0.6)
    assert child.exploitation_for_parent(zero_sum=False) == pytest.approx(-0.6)


def test_backup_flips_sign_in_zero_sum_game() -> None:
    environment = TicTacToeEnvironment()
    engine = MCTS(environment, SearchConfig(simulations=1))
    root = engine.set_root(environment.initial_state())
    child_state = environment.next_state(root.state, 0)
    child = engine._new_node(child_state, parent=root, action_from_parent=0)
    root.children[0] = child

    # -1 belongs to O, who is to move at the child; its parent X receives +1.
    engine._backpropagate(child, -1.0, None)

    assert child.visits == 1
    assert child.mean_value == -1.0
    assert root.visits == 1
    assert root.mean_value == 1.0


def test_search_visit_accounting_and_legal_children() -> None:
    environment = TicTacToeEnvironment()
    engine = MCTS(environment, SearchConfig(simulations=100, random_seed=7))
    state = environment.initial_state()

    result = engine.search(state)

    assert result.root.visits == 100
    assert sum(child.visits for child in result.root.children.values()) == 100
    assert set(result.root.children).issubset(environment.legal_actions(state))
    assert result.action in environment.legal_actions(state)


def test_search_takes_available_winning_move() -> None:
    environment = TicTacToeEnvironment()
    state = environment.parse_state("XX./OO./...")
    engine = MCTS(environment, SearchConfig(simulations=1_500, random_seed=11))

    result = engine.search(state)

    assert result.action == 2

