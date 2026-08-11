"""The minimal environment contract consumed by pure MCTS.

The search engine knows nothing about boards, clinicians, rooms, or rewards.  It
only asks an environment for legal actions, transitions, terminal values, and
stable state keys.  Legal action generation is also the action mask: illegal
choices never enter the tree, which is safer and cheaper than creating them and
penalising them later.
"""

from __future__ import annotations

from typing import Any, Hashable, Protocol, Sequence, runtime_checkable


@runtime_checkable
class SearchEnvironment(Protocol):
    """Protocol implemented by deterministic search environments.

    ``is_zero_sum`` controls backup semantics.  In a zero-sum game the value to
    one player is the negative of the value to the other, so the search flips a
    sign at each level.  In a single-agent problem every node has the same
    decision-maker and no sign flip is applied.
    """

    name: str
    is_zero_sum: bool

    def initial_state(self) -> Any:
        """Return the default starting state."""

    def legal_actions(self, state: Any) -> Sequence[Hashable]:
        """Return every and only legal action for ``state``."""

    def next_state(self, state: Any, action: Hashable) -> Any:
        """Apply a legal action without mutating ``state``."""

    def is_terminal(self, state: Any) -> bool:
        """Return whether no more decisions remain."""

    def current_player(self, state: Any) -> Hashable:
        """Return the player or decision-maker whose perspective owns the node."""

    def terminal_value(self, state: Any, perspective: Hashable) -> float:
        """Return a bounded terminal value in [-1, 1] for ``perspective``."""

    def heuristic_value(self, state: Any, perspective: Hashable) -> float:
        """Estimate a nonterminal state when a rollout depth limit is reached."""

    def state_key(self, state: Any) -> Hashable:
        """Return a stable identity used to validate tree reuse."""

    def action_label(self, action: Hashable) -> str:
        """Return a concise human-readable action label."""

