from mcts_lab.core.search import MCTS, SearchConfig
from mcts_lab.environments.tictactoe import TicTacToeEnvironment


def test_promoting_expanded_child_preserves_statistics() -> None:
    environment = TicTacToeEnvironment()
    engine = MCTS(environment, SearchConfig(simulations=100, tree_reuse=True, random_seed=3))
    state = environment.initial_state()
    result = engine.search(state)
    child = result.root.children[result.action]
    child_visits = child.visits
    next_state = environment.next_state(state, result.action)

    promoted = engine.advance_root(result.action, next_state)

    assert promoted is child
    assert promoted.parent is None
    assert promoted.action_from_parent is None
    assert promoted.visits == child_visits
    assert promoted.state_key == environment.state_key(next_state)


def test_unexpanded_observed_action_creates_safe_fresh_root() -> None:
    environment = TicTacToeEnvironment()
    engine = MCTS(environment, SearchConfig(simulations=1, tree_reuse=True, random_seed=1))
    state = environment.initial_state()
    root = engine.set_root(state)
    unexpanded_action = 8
    assert unexpanded_action not in root.children
    next_state = environment.next_state(state, unexpanded_action)

    promoted = engine.advance_root(unexpanded_action, next_state)

    assert promoted.state_key == environment.state_key(next_state)
    assert promoted.visits == 0


def test_tree_reuse_can_be_disabled() -> None:
    environment = TicTacToeEnvironment()
    engine = MCTS(environment, SearchConfig(simulations=20, tree_reuse=False, random_seed=5))
    state = environment.initial_state()
    result = engine.search(state)
    old_child = result.root.children[result.action]
    next_state = environment.next_state(state, result.action)

    fresh = engine.advance_root(result.action, next_state)

    assert fresh is not old_child
    assert fresh.visits == 0

