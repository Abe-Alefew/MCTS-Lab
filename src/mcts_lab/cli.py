"""Rich, interactive command-line interface for MCTS Lab."""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich import box
from rich.align import Align
from rich.console import Console
from rich.panel import Panel
from rich.prompt import IntPrompt
from rich.table import Table
from rich.text import Text

from mcts_lab.core.search import MCTS, SearchConfig
from mcts_lab.environments.clinic_scheduling import ClinicAction, ClinicEnvironment, ClinicState
from mcts_lab.environments.tictactoe import TicTacToeEnvironment, TicTacToeState
from mcts_lab.serialization import search_result_dict, write_json

app = typer.Typer(
    name="mcts-lab",
    help="Pure Monte Carlo Tree Search, made visible.",
    no_args_is_help=True,
    rich_markup_mode="rich",
    pretty_exceptions_show_locals=False,
)
console = Console()


def _banner() -> None:
    title = Text("MCTS LAB", style="bold bright_cyan")
    subtitle = Text("selection · expansion · rollout · backup", style="dim")
    console.print(Panel(Align.center(Text.assemble(title, "\n", subtitle)), border_style="bright_blue", box=box.DOUBLE))


def _board_table(environment: TicTacToeEnvironment, state: TicTacToeState, *, positions: bool = True) -> Table:
    table = Table(show_header=False, box=box.HEAVY, border_style="bright_blue", pad_edge=False)
    for _ in range(3):
        table.add_column(justify="center", width=5)
    for row in environment.board_rows(state, show_positions=positions):
        styled = []
        for cell in row:
            style = "bold bright_cyan" if cell == "X" else "bold bright_magenta" if cell == "O" else "dim"
            styled.append(Text(cell, style=style))
        table.add_row(*styled)
    return table


def _stats_table(engine: MCTS, *, limit: int = 9) -> Table:
    table = Table(title="Root search statistics", box=box.ROUNDED, header_style="bold bright_cyan")
    table.add_column("Action")
    table.add_column("Visits", justify="right")
    table.add_column("Q for parent", justify="right")
    table.add_column("UCT", justify="right")
    for row in engine.root_statistics()[:limit]:
        table.add_row(
            str(row["action"]),
            str(row["visits"]),
            f'{row["parent_exploitation"]:+.3f}',
            f'{row["uct"]:.3f}',
        )
    return table


@app.command()
def play(
    game: Annotated[str, typer.Argument(help="Environment to play (currently: tictactoe)")] = "tictactoe",
    human: Annotated[str, typer.Option("--human", "-h", help="Your mark: X or O")] = "X",
    simulations: Annotated[int, typer.Option("--simulations", "-n", min=1)] = 1_000,
    exploration: Annotated[float, typer.Option("--exploration", "-c", min=0.0)] = 2**0.5,
    seed: Annotated[int | None, typer.Option("--seed", help="Seed for a repeatable game")] = None,
    no_reuse: Annotated[bool, typer.Option("--no-reuse", help="Disable subtree reuse")] = False,
) -> None:
    """Play an attractive interactive game against pure MCTS."""

    if game.lower() != "tictactoe":
        raise typer.BadParameter("play currently supports only tictactoe")
    human = human.upper()
    if human not in ("X", "O"):
        raise typer.BadParameter("--human must be X or O")

    _banner()
    environment = TicTacToeEnvironment()
    engine = MCTS(
        environment,
        SearchConfig(
            simulations=simulations,
            exploration_constant=exploration,
            tree_reuse=not no_reuse,
            random_seed=seed,
        ),
    )
    state = environment.initial_state()
    engine.set_root(state)
    console.print(f"You are [bold]{human}[/bold]. Empty cells display their number.\n")

    while not environment.is_terminal(state):
        console.print(_board_table(environment, state))
        if state.turn == human:
            legal = set(environment.legal_actions(state))
            while True:
                choice = IntPrompt.ask(f"[bold bright_green]{human}[/bold bright_green], choose a cell", default=5)
                action = choice - 1
                if action in legal:
                    break
                console.print("[bold red]That cell is not legal. Choose an empty cell from 1 to 9.[/bold red]")
        else:
            with console.status("[bright_cyan]MCTS is imagining possible games...[/bright_cyan]", spinner="dots12"):
                result = engine.search(state)
            action = int(result.action)
            console.print(
                Panel(
                    f"MCTS chooses [bold bright_yellow]cell {action + 1}[/bold bright_yellow]\n"
                    f"{result.simulations:,} simulations · {result.elapsed_seconds:.3f}s · "
                    f"root value {result.root_value:+.3f}",
                    border_style="bright_yellow",
                )
            )
            console.print(_stats_table(engine))

        next_state = environment.next_state(state, action)
        engine.advance_root(action, next_state)
        state = next_state
        console.print()

    console.print(_board_table(environment, state, positions=False))
    winner = environment.winner(state)
    if winner is None:
        message, style = "Draw — both sides held the line.", "bold yellow"
    elif winner == human:
        message, style = f"You win as {human}!", "bold bright_green"
    else:
        message, style = f"MCTS wins as {winner}.", "bold bright_magenta"
    console.print(Panel(Align.center(Text(message, style=style)), box=box.DOUBLE))


@app.command()
def solve(
    state: Annotated[str, typer.Argument(help='Board such as "X.O/.../..."')],
    simulations: Annotated[int, typer.Option("--simulations", "-n", min=1)] = 2_000,
    exploration: Annotated[float, typer.Option("--exploration", "-c", min=0.0)] = 2**0.5,
    seed: Annotated[int | None, typer.Option("--seed")] = None,
    json_output: Annotated[bool, typer.Option("--json", help="Print machine-readable JSON")] = False,
) -> None:
    """Search a supplied Tic-Tac-Toe position."""

    environment = TicTacToeEnvironment()
    try:
        board = environment.parse_state(state)
        engine = MCTS(environment, SearchConfig(simulations, exploration, random_seed=seed))
        result = engine.search(board)
    except ValueError as exc:
        console.print(f"[bold red]Invalid position:[/bold red] {exc}")
        raise typer.Exit(2) from exc

    payload = search_result_dict(result, engine)
    if json_output:
        typer.echo(json.dumps(payload, indent=2, default=str))
        return
    _banner()
    console.print(_board_table(environment, board))
    console.print(
        Panel(
            f"Best move: [bold bright_yellow]{environment.action_label(result.action)}[/bold bright_yellow]\n"
            f"Root value: {result.root_value:+.3f} · {result.simulations:,} simulations",
            title=f"{board.turn} to move",
            border_style="bright_green",
        )
    )
    console.print(_stats_table(engine))


def _agent_action(agent: str, state: TicTacToeState, environment: TicTacToeEnvironment, engine: MCTS, rng: random.Random) -> int:
    if agent == "random":
        return int(rng.choice(list(environment.legal_actions(state))))
    return int(engine.search(state).action)


@app.command()
def benchmark(
    games: Annotated[int, typer.Option("--games", "-g", min=1)] = 100,
    simulations: Annotated[int, typer.Option("--simulations", "-n", min=1)] = 500,
    x_agent: Annotated[str, typer.Option("--x-agent", help="mcts or random")] = "mcts",
    o_agent: Annotated[str, typer.Option("--o-agent", help="mcts or random")] = "random",
    seed: Annotated[int, typer.Option("--seed")] = 42,
) -> None:
    """Benchmark MCTS and random Tic-Tac-Toe agents."""

    if x_agent not in {"mcts", "random"} or o_agent not in {"mcts", "random"}:
        raise typer.BadParameter("agents must be mcts or random")
    _banner()
    environment = TicTacToeEnvironment()
    rng = random.Random(seed)
    counts = {"X": 0, "O": 0, "draw": 0}
    with console.status(f"[bright_cyan]Playing {games} synthetic games...[/bright_cyan]", spinner="earth"):
        for game_index in range(games):
            state = environment.initial_state()
            x_engine = MCTS(environment, SearchConfig(simulations=simulations, random_seed=seed + game_index * 2))
            o_engine = MCTS(environment, SearchConfig(simulations=simulations, random_seed=seed + game_index * 2 + 1))
            x_engine.set_root(state)
            o_engine.set_root(state)
            while not environment.is_terminal(state):
                agent = x_agent if state.turn == "X" else o_agent
                engine = x_engine if state.turn == "X" else o_engine
                action = _agent_action(agent, state, environment, engine, rng)
                next_state = environment.next_state(state, action)
                x_engine.advance_root(action, next_state)
                o_engine.advance_root(action, next_state)
                state = next_state
            winner = environment.winner(state)
            counts[winner or "draw"] += 1

    table = Table(title="Benchmark results", box=box.DOUBLE_EDGE, header_style="bold bright_cyan")
    table.add_column("Outcome")
    table.add_column("Count", justify="right")
    table.add_column("Rate", justify="right")
    for label in ("X", "O", "draw"):
        table.add_row(label, str(counts[label]), f"{counts[label] / games:.1%}")
    console.print(table)
    console.print(f"[dim]X={x_agent}, O={o_agent}, simulations={simulations}, seed={seed}[/dim]")


def _clinic_table(environment: ClinicEnvironment, state: ClinicState) -> Table:
    table = Table(title="Synthetic clinic schedule", box=box.ROUNDED, header_style="bold bright_cyan")
    for column in ("Request", "Priority", "Specialty", "Status", "Clinician", "Room", "Start", "Duration"):
        table.add_column(column, justify="right" if column in {"Priority", "Duration"} else "left")
    for row in environment.schedule_rows(state):
        status_style = "bright_green" if row["status"] == "scheduled" else "bright_red"
        table.add_row(
            str(row["request"]),
            str(row["priority"]),
            str(row["specialty"]),
            f"[{status_style}]{row['status']}[/{status_style}]",
            str(row["clinician"]),
            str(row["room"]),
            str(row["start"]),
            str(row["duration_slots"]),
        )
    return table


@app.command()
def schedule(
    config: Annotated[Path, typer.Option("--config", "-f", exists=True, dir_okay=False)] = Path("configs/clinic.yaml"),
    method: Annotated[str, typer.Option("--method", "-m", help="mcts, greedy, or random")] = "mcts",
    simulations: Annotated[int, typer.Option("--simulations", "-n", min=1)] = 1_500,
    exploration: Annotated[float, typer.Option("--exploration", "-c", min=0.0)] = 2**0.5,
    rollout_depth: Annotated[int | None, typer.Option("--rollout-depth", min=1)] = None,
    seed: Annotated[int, typer.Option("--seed")] = 42,
    export: Annotated[Path | None, typer.Option("--export", help="Write schedule and metrics to JSON")] = None,
) -> None:
    """Build a synthetic clinic schedule with MCTS or a baseline."""

    if method not in {"mcts", "greedy", "random"}:
        raise typer.BadParameter("--method must be mcts, greedy, or random")
    _banner()
    try:
        environment = ClinicEnvironment.from_yaml(config)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        console.print(f"[bold red]Invalid clinic configuration:[/bold red] {exc}")
        raise typer.Exit(2) from exc

    state = environment.initial_state()
    rng = random.Random(seed)
    engine = MCTS(
        environment,
        SearchConfig(
            simulations=simulations,
            exploration_constant=exploration,
            max_rollout_depth=rollout_depth,
            tree_reuse=True,
            random_seed=seed,
        ),
    )
    engine.set_root(state)
    decisions: list[dict[str, object]] = []
    with console.status(f"[bright_cyan]Planning with {method.upper()}...[/bright_cyan]", spinner="aesthetic"):
        while not environment.is_terminal(state):
            request = environment.current_request(state)
            if method == "mcts":
                result = engine.search(state)
                action = result.action
                decision = {
                    "request": request.id if request else "?",
                    "action": environment.action_label(action),
                    "root_value": result.root_value,
                    "simulations": result.simulations,
                }
            elif method == "greedy":
                action = environment.greedy_action(state)
                decision = {"request": request.id if request else "?", "action": environment.action_label(action)}
            else:
                action = rng.choice(list(environment.legal_actions(state)))
                decision = {"request": request.id if request else "?", "action": environment.action_label(action)}
            assert isinstance(action, ClinicAction)
            next_state = environment.next_state(state, action)
            engine.advance_root(action, next_state)
            state = next_state
            decisions.append(decision)

    console.print(_clinic_table(environment, state))
    metrics = environment.reward_metrics(state)
    metric_table = Table(title="Reward decomposition", box=box.SIMPLE_HEAVY, header_style="bold bright_magenta")
    metric_table.add_column("Metric")
    metric_table.add_column("Value", justify="right")
    for key, value in metrics.items():
        metric_table.add_row(key.replace("_", " ").title(), f"{value:.3f}")
    console.print(metric_table)
    console.print(
        Panel(
            "Synthetic operations-planning demonstration only — no real patient data and no medical recommendations.",
            border_style="yellow",
        )
    )

    if export:
        payload = {
            "method": method,
            "config": str(config),
            "schedule": environment.schedule_rows(state),
            "metrics": metrics,
            "decisions": decisions,
        }
        path = write_json(payload, export)
        console.print(f"[bright_green]Exported:[/bright_green] {path.resolve()}")


@app.command()
def trace(
    state: Annotated[str, typer.Argument(help='Board such as "X.O/.../..."')] = ".../.../...",
    simulations: Annotated[int, typer.Option("--simulations", "-n", min=1)] = 100,
    trace_simulations: Annotated[int, typer.Option("--trace-simulations", "-t", min=1)] = 10,
    output: Annotated[Path, typer.Option("--output", "-o")] = Path("outputs/tree-trace.json"),
    seed: Annotated[int, typer.Option("--seed")] = 42,
) -> None:
    """Export detailed selection/expansion/rollout/backup traces."""

    environment = TicTacToeEnvironment()
    try:
        board = environment.parse_state(state)
        engine = MCTS(
            environment,
            SearchConfig(
                simulations=simulations,
                random_seed=seed,
                trace_simulations=min(trace_simulations, simulations),
            ),
        )
        result = engine.search(board)
    except ValueError as exc:
        console.print(f"[bold red]Cannot trace position:[/bold red] {exc}")
        raise typer.Exit(2) from exc
    path = write_json(search_result_dict(result, engine), output)
    console.print(Panel(f"Trace written to [bold bright_green]{path.resolve()}[/bold bright_green]", border_style="green"))


@app.command("app")
def launch_app() -> None:
    """Launch the Streamlit visualizer."""

    candidates = (
        Path.cwd() / "app" / "streamlit_app.py",
        Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py",
    )
    app_path = next((candidate for candidate in candidates if candidate.exists()), candidates[0])
    if not app_path.exists():
        console.print("[bold red]Cannot find app/streamlit_app.py. Run this command from the project root.[/bold red]")
        raise typer.Exit(2)
    console.print(Panel("Launching the visual MCTS laboratory in your browser...", border_style="bright_cyan"))
    raise typer.Exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(app_path)]))


if __name__ == "__main__":
    app()
