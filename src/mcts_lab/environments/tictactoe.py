"""Immutable Tic-Tac-Toe environment with strict legal-action masking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable, Sequence

EMPTY = "."
PLAYERS = ("X", "O")
WINNING_LINES = (
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
    (0, 4, 8),
    (2, 4, 6),
)


@dataclass(frozen=True, slots=True)
class TicTacToeState:
    board: tuple[str, ...] = (EMPTY,) * 9
    turn: str = "X"

    def __post_init__(self) -> None:
        if len(self.board) != 9:
            raise ValueError("a Tic-Tac-Toe board must contain exactly nine cells")
        if any(cell not in (EMPTY, *PLAYERS) for cell in self.board):
            raise ValueError("board cells must be X, O, or .")
        if self.turn not in PLAYERS:
            raise ValueError("turn must be X or O")


class TicTacToeEnvironment:
    """Two-player, deterministic, zero-sum Tic-Tac-Toe."""

    name = "tictactoe"
    is_zero_sum = True

    def initial_state(self) -> TicTacToeState:
        return TicTacToeState()

    def legal_actions(self, state: TicTacToeState) -> Sequence[int]:
        if self.is_terminal(state):
            return ()
        # This is action masking in its safest form: only empty cells are ever
        # offered to MCTS, so an illegal branch cannot be selected or expanded.
        return tuple(index for index, cell in enumerate(state.board) if cell == EMPTY)

    def next_state(self, state: TicTacToeState, action: Hashable) -> TicTacToeState:
        if not isinstance(action, int) or isinstance(action, bool) or action not in range(9):
            raise ValueError("action must be an integer cell index from 0 to 8")
        if self.is_terminal(state):
            raise ValueError("cannot play from a terminal state")
        if state.board[action] != EMPTY:
            raise ValueError(f"cell {action + 1} is already occupied")
        board = list(state.board)
        board[action] = state.turn
        next_turn = "O" if state.turn == "X" else "X"
        return TicTacToeState(tuple(board), next_turn)

    def is_terminal(self, state: TicTacToeState) -> bool:
        return self.winner(state) is not None or EMPTY not in state.board

    def current_player(self, state: TicTacToeState) -> str:
        return state.turn

    def winner(self, state: TicTacToeState) -> str | None:
        for a, b, c in WINNING_LINES:
            if state.board[a] != EMPTY and state.board[a] == state.board[b] == state.board[c]:
                return state.board[a]
        return None

    def terminal_value(self, state: TicTacToeState, perspective: Hashable) -> float:
        if not self.is_terminal(state):
            raise ValueError("terminal_value requires a terminal state")
        if perspective not in PLAYERS:
            raise ValueError("perspective must be X or O")
        winner = self.winner(state)
        if winner is None:
            return 0.0
        return 1.0 if winner == perspective else -1.0

    def heuristic_value(self, state: TicTacToeState, perspective: Hashable) -> float:
        """Small bounded estimate used only when a rollout cutoff is requested.

        Pure terminal rollouts are the default.  This lightweight evaluator
        counts still-open winning lines and intentionally contains no learned
        parameters.
        """

        if self.is_terminal(state):
            return self.terminal_value(state, perspective)
        opponent = "O" if perspective == "X" else "X"
        own_open = 0
        opponent_open = 0
        for line in WINNING_LINES:
            cells = {state.board[index] for index in line}
            if opponent not in cells:
                own_open += 1
            if perspective not in cells:
                opponent_open += 1
        return max(-1.0, min(1.0, (own_open - opponent_open) / len(WINNING_LINES)))

    def state_key(self, state: TicTacToeState) -> tuple[tuple[str, ...], str]:
        # Deliberately no symmetry canonicalization: the exact board is the key.
        return state.board, state.turn

    def action_label(self, action: Hashable) -> str:
        return f"cell {int(action) + 1}"

    def parse_state(self, text: str) -> TicTacToeState:
        """Parse ``X.O/.../...`` or a compact nine-character board.

        The next player is inferred from mark counts.  Impossible counts and
        positions in which both players win are rejected.
        """

        cleaned = text.strip().upper().replace("/", "").replace(" ", "").replace("-", EMPTY)
        if len(cleaned) != 9:
            raise ValueError("state must contain nine cells, e.g. X.O/.../...")
        board = tuple(cleaned)
        x_count = board.count("X")
        o_count = board.count("O")
        if x_count not in (o_count, o_count + 1):
            raise ValueError("invalid mark counts: X starts and players alternate")
        turn = "X" if x_count == o_count else "O"
        state = TicTacToeState(board, turn)
        winners = {
            board[a]
            for a, b, c in WINNING_LINES
            if board[a] != EMPTY and board[a] == board[b] == board[c]
        }
        if len(winners) > 1:
            raise ValueError("invalid board: both players cannot win")
        if winners == {"X"} and x_count != o_count + 1:
            raise ValueError("invalid board: X's win has inconsistent move counts")
        if winners == {"O"} and x_count != o_count:
            raise ValueError("invalid board: O's win has inconsistent move counts")
        return state

    @staticmethod
    def board_rows(state: TicTacToeState, *, show_positions: bool = False) -> list[list[str]]:
        values: list[str] = []
        for index, cell in enumerate(state.board):
            values.append(str(index + 1) if show_positions and cell == EMPTY else (" " if cell == EMPTY else cell))
        return [values[0:3], values[3:6], values[6:9]]

