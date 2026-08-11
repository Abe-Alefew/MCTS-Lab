import json

from typer.testing import CliRunner

from mcts_lab.cli import app

runner = CliRunner()


def test_help_lists_main_commands() -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "play" in result.stdout
    assert "solve" in result.stdout
    assert "schedule" in result.stdout
    assert "trace" in result.stdout


def test_solve_can_return_json() -> None:
    result = runner.invoke(
        app,
        ["solve", "XX./OO./...", "--simulations", "100", "--seed", "7", "--json"],
    )

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["selected_action"] == "cell 3"
    assert payload["simulations"] == 100


def test_invalid_board_has_nonzero_exit_code() -> None:
    result = runner.invoke(app, ["solve", "invalid"])

    assert result.exit_code == 2

