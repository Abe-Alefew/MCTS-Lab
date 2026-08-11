"""Search-tree node and UCT statistics."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import log, sqrt
from typing import Any, Hashable


@dataclass(slots=True)
class Node:
    """One state in the asymmetric MCTS tree.

    Mathematical convention
    -----------------------
    ``value_sum / visits`` is Q(s), the empirical mean outcome from the
    perspective of the player *to move at this node*.  A child therefore stores
    the opponent's perspective in a two-player game.  When its parent scores
    that child, exploitation is ``-child.mean_value``.  Single-agent search uses
    ``child.mean_value`` directly.

    Children hold the statistics for their incoming edges.  This common design
    keeps the implementation compact: ``child.visits`` is N(s, a), while the
    parent's visit count is N(s).
    """

    state: Any
    state_key: Hashable
    player_to_move: Hashable
    parent: Node | None = None
    action_from_parent: Hashable | None = None
    untried_actions: list[Hashable] = field(default_factory=list)
    children: dict[Hashable, Node] = field(default_factory=dict)
    visits: int = 0
    value_sum: float = 0.0

    @property
    def mean_value(self) -> float:
        """Empirical value Q = W/N, or zero before the first visit."""

        return self.value_sum / self.visits if self.visits else 0.0

    @property
    def is_fully_expanded(self) -> bool:
        return not self.untried_actions

    def exploitation_for_parent(self, *, zero_sum: bool) -> float:
        """Convert this node's value into its parent's perspective."""

        return -self.mean_value if zero_sum else self.mean_value

    def uct_score(self, parent_visits: int, exploration_constant: float, *, zero_sum: bool) -> float:
        """Return UCT(s,a) = Q(s,a) + c sqrt(log N(s) / N(s,a)).

        An unvisited action is assigned positive infinity so every expanded
        child is sampled before visit counts decide the balance.  This is local
        coverage at one node, not a globally breadth-first search guarantee.
        """

        if self.visits == 0:
            return float("inf")
        exploitation = self.exploitation_for_parent(zero_sum=zero_sum)
        exploration = exploration_constant * sqrt(log(max(1, parent_visits)) / self.visits)
        return exploitation + exploration

    def lineage(self) -> list[Node]:
        """Return nodes from the root through this node."""

        nodes: list[Node] = []
        cursor: Node | None = self
        while cursor is not None:
            nodes.append(cursor)
            cursor = cursor.parent
        return list(reversed(nodes))

