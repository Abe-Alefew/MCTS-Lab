"""A reusable, neural-network-free Monte Carlo Tree Search implementation."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Hashable

from mcts_lab.core.environment import SearchEnvironment
from mcts_lab.core.node import Node
from mcts_lab.core.tracing import NodeUpdate, SimulationTrace


@dataclass(frozen=True, slots=True)
class SearchConfig:
    """Configuration for a pure UCT search."""

    simulations: int = 1_000
    exploration_constant: float = 2**0.5
    max_rollout_depth: int | None = None
    tree_reuse: bool = True
    random_seed: int | None = None
    trace_simulations: int = 0

    def __post_init__(self) -> None:
        if self.simulations <= 0:
            raise ValueError("simulations must be positive")
        if self.exploration_constant < 0:
            raise ValueError("exploration_constant cannot be negative")
        if self.max_rollout_depth is not None and self.max_rollout_depth <= 0:
            raise ValueError("max_rollout_depth must be positive when provided")
        if self.trace_simulations < 0:
            raise ValueError("trace_simulations cannot be negative")


@dataclass(slots=True)
class SearchResult:
    action: Hashable
    root: Node
    simulations: int
    elapsed_seconds: float
    traces: list[SimulationTrace] = field(default_factory=list)

    @property
    def simulations_per_second(self) -> float:
        return self.simulations / self.elapsed_seconds if self.elapsed_seconds else float("inf")

    @property
    def root_value(self) -> float:
        return self.root.mean_value


class MCTS:
    """Pure MCTS using selection, expansion, random rollout, and backup.

    No policy network, value network, symmetry cache, or transposition table is
    used.  The only engineering refinement is optional subtree reuse.  Legal
    action masking is provided by each environment's ``legal_actions`` method.
    """

    def __init__(self, environment: SearchEnvironment, config: SearchConfig | None = None) -> None:
        self.environment = environment
        self.config = config or SearchConfig()
        self.rng = random.Random(self.config.random_seed)
        self.root: Node | None = None

    def _new_node(
        self,
        state: Any,
        *,
        parent: Node | None = None,
        action_from_parent: Hashable | None = None,
    ) -> Node:
        actions = [] if self.environment.is_terminal(state) else list(self.environment.legal_actions(state))
        return Node(
            state=state,
            state_key=self.environment.state_key(state),
            player_to_move=self.environment.current_player(state),
            parent=parent,
            action_from_parent=action_from_parent,
            untried_actions=actions,
        )

    def set_root(self, state: Any) -> Node:
        """Use an existing matching root when permitted; otherwise start fresh."""

        key = self.environment.state_key(state)
        if self.config.tree_reuse and self.root is not None and self.root.state_key == key:
            return self.root
        self.root = self._new_node(state)
        return self.root

    def advance_root(self, action: Hashable, resulting_state: Any | None = None) -> Node:
        """Promote the played child, preserving its visits and descendants.

        If that action was never expanded, a fresh root is created from the real
        resulting state.  Search statistics are never attached to a mismatched
        state, which is the central safety invariant of tree reuse.
        """

        if self.root is None:
            raise RuntimeError("cannot advance a tree before setting/searching a root")
        observed_state = (
            resulting_state
            if resulting_state is not None
            else self.environment.next_state(self.root.state, action)
        )
        observed_key = self.environment.state_key(observed_state)
        child = self.root.children.get(action)
        if self.config.tree_reuse and child is not None and child.state_key == observed_key:
            child.parent = None
            child.action_from_parent = None
            self.root = child
        else:
            self.root = self._new_node(observed_state)
        return self.root

    def search(self, state: Any) -> SearchResult:
        root = self.set_root(state)
        if self.environment.is_terminal(root.state):
            raise ValueError("cannot search from a terminal state")
        if not root.untried_actions and not root.children:
            raise ValueError("nonterminal state has no legal actions")

        traces: list[SimulationTrace] = []
        started = perf_counter()
        for simulation_index in range(1, self.config.simulations + 1):
            trace = SimulationTrace(simulation=simulation_index) if simulation_index <= self.config.trace_simulations else None
            leaf = self._select_and_expand(root, trace)
            leaf_value = self._rollout(leaf.state, trace)
            if trace is not None:
                trace.leaf_value = leaf_value
            self._backpropagate(leaf, leaf_value, trace)
            if trace is not None:
                traces.append(trace)

        elapsed = perf_counter() - started
        # Robust-child selection chooses the most visited move.  Q can be noisy;
        # visits summarize both estimated quality and confidence accumulated by UCT.
        action, _ = max(
            root.children.items(),
            key=lambda item: (item[1].visits, item[1].exploitation_for_parent(zero_sum=self.environment.is_zero_sum)),
        )
        return SearchResult(action, root, self.config.simulations, elapsed, traces)

    def _select_and_expand(self, root: Node, trace: SimulationTrace | None) -> Node:
        node = root
        if trace is not None:
            trace.selected_path.append(str(node.state_key))

        # Selection descends through fully expanded states according to UCT.
        while not self.environment.is_terminal(node.state) and node.is_fully_expanded:
            node = max(
                node.children.values(),
                key=lambda child: child.uct_score(
                    node.visits,
                    self.config.exploration_constant,
                    zero_sum=self.environment.is_zero_sum,
                ),
            )
            if trace is not None:
                trace.selected_path.append(str(node.state_key))

        # Expansion adds exactly one legal action, keeping the tree asymmetric.
        if not self.environment.is_terminal(node.state) and node.untried_actions:
            action_index = self.rng.randrange(len(node.untried_actions))
            action = node.untried_actions.pop(action_index)
            child_state = self.environment.next_state(node.state, action)
            child = self._new_node(child_state, parent=node, action_from_parent=action)
            node.children[action] = child
            node = child
            if trace is not None:
                trace.expanded_action = self.environment.action_label(action)
                trace.selected_path.append(str(node.state_key))
        return node

    def _rollout(self, state: Any, trace: SimulationTrace | None) -> float:
        rollout_state = state
        perspective = self.environment.current_player(state)
        depth = 0
        while not self.environment.is_terminal(rollout_state):
            if self.config.max_rollout_depth is not None and depth >= self.config.max_rollout_depth:
                return float(self.environment.heuristic_value(rollout_state, perspective))
            actions = list(self.environment.legal_actions(rollout_state))
            if not actions:
                raise RuntimeError("environment returned no actions for a nonterminal rollout state")
            action = self.rng.choice(actions)
            if trace is not None:
                trace.rollout_actions.append(self.environment.action_label(action))
            rollout_state = self.environment.next_state(rollout_state, action)
            depth += 1
        return float(self.environment.terminal_value(rollout_state, perspective))

    def _backpropagate(self, leaf: Node, leaf_value: float, trace: SimulationTrace | None) -> None:
        """Update leaf-to-root statistics using the documented perspective rule.

        ``leaf_value`` belongs to the player to move at the rollout's initial
        leaf.  Moving to a parent swaps players in zero-sum games, so the sign is
        negated once per edge.  Single-agent scheduling keeps the value intact.
        """

        node: Node | None = leaf
        value = leaf_value
        while node is not None:
            node.visits += 1
            node.value_sum += value
            if trace is not None:
                trace.updates.append(
                    NodeUpdate(str(node.state_key), node.visits, node.value_sum, node.mean_value)
                )
            node = node.parent
            if self.environment.is_zero_sum:
                value = -value

    def root_statistics(self) -> list[dict[str, Any]]:
        """Return child UCT components for display and export."""

        if self.root is None:
            return []
        rows: list[dict[str, Any]] = []
        for action, child in self.root.children.items():
            exploitation = child.exploitation_for_parent(zero_sum=self.environment.is_zero_sum)
            score = child.uct_score(
                self.root.visits,
                self.config.exploration_constant,
                zero_sum=self.environment.is_zero_sum,
            )
            rows.append(
                {
                    "action": self.environment.action_label(action),
                    "visits": child.visits,
                    "value_sum": child.value_sum,
                    "child_mean": child.mean_value,
                    "parent_exploitation": exploitation,
                    "uct": score,
                }
            )
        return sorted(rows, key=lambda row: row["visits"], reverse=True)
