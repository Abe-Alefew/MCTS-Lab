"""Serializable search traces used by the CLI and Streamlit UI."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class NodeUpdate:
    state: str
    visits: int
    value_sum: float
    mean_value: float


@dataclass(slots=True)
class SimulationTrace:
    simulation: int
    selected_path: list[str] = field(default_factory=list)
    expanded_action: str | None = None
    rollout_actions: list[str] = field(default_factory=list)
    leaf_value: float = 0.0
    updates: list[NodeUpdate] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

