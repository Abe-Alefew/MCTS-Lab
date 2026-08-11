import json

from mcts_lab.core.search import MCTS, SearchConfig
from mcts_lab.environments.tictactoe import TicTacToeEnvironment
from mcts_lab.serialization import search_result_dict, write_json


def test_trace_contains_all_four_mcts_phases() -> None:
    environment = TicTacToeEnvironment()
    engine = MCTS(environment, SearchConfig(simulations=5, trace_simulations=2, random_seed=2))

    result = engine.search(environment.initial_state())

    assert len(result.traces) == 2
    first = result.traces[0]
    assert first.selected_path
    assert first.expanded_action is not None
    assert first.rollout_actions
    assert first.updates


def test_json_export_round_trip(tmp_path) -> None:
    environment = TicTacToeEnvironment()
    engine = MCTS(environment, SearchConfig(simulations=10, trace_simulations=1, random_seed=2))
    result = engine.search(environment.initial_state())
    payload = search_result_dict(result, engine)

    output = write_json(payload, tmp_path / "trace.json")
    loaded = json.loads(output.read_text(encoding="utf-8"))

    assert loaded["selected_action"].startswith("cell")
    assert loaded["simulations"] == 10
    assert len(loaded["traces"]) == 1

