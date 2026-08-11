"""JSON-friendly representations for search output and saved traces."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mcts_lab.core.search import MCTS, SearchResult


def search_result_dict(result: SearchResult, engine: MCTS) -> dict[str, Any]:
    return {
        "selected_action": engine.environment.action_label(result.action),
        "simulations": result.simulations,
        "elapsed_seconds": result.elapsed_seconds,
        "simulations_per_second": result.simulations_per_second,
        "root_visits": result.root.visits,
        "root_value": result.root_value,
        "children": engine.root_statistics(),
        "traces": [trace.to_dict() for trace in result.traces],
    }


def write_json(data: Any, path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    return output

