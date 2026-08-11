"""Synthetic clinic appointment scheduling as a single-agent search problem.

This environment is an operations-research teaching simulator.  It uses no real
patient data and makes no diagnostic or treatment recommendation.  Hard room,
clinician, specialty, and time constraints are encoded in legal actions, so the
search cannot construct an invalid schedule.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Hashable, Mapping, Sequence

import yaml

SCHEDULER = "scheduler"


@dataclass(frozen=True, slots=True)
class Clinician:
    id: str
    specialty: str


@dataclass(frozen=True, slots=True)
class Room:
    id: str


@dataclass(frozen=True, slots=True)
class AppointmentRequest:
    id: str
    specialty: str
    duration: int
    earliest_slot: int
    latest_slot: int
    priority: int = 1
    no_show_probability: float = 0.0

    def __post_init__(self) -> None:
        if self.duration <= 0:
            raise ValueError(f"request {self.id}: duration must be positive")
        if self.earliest_slot < 0 or self.latest_slot < self.earliest_slot:
            raise ValueError(f"request {self.id}: invalid scheduling window")
        if not 1 <= self.priority <= 5:
            raise ValueError(f"request {self.id}: priority must be between 1 and 5")
        if not 0.0 <= self.no_show_probability <= 1.0:
            raise ValueError(f"request {self.id}: no_show_probability must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class ClinicAction:
    kind: str
    clinician_id: str | None = None
    room_id: str | None = None
    start_slot: int | None = None

    @classmethod
    def defer(cls) -> ClinicAction:
        return cls("defer")


@dataclass(frozen=True, slots=True)
class Assignment:
    request_id: str
    action: ClinicAction


@dataclass(frozen=True, slots=True)
class ClinicState:
    request_index: int
    clinician_busy: tuple[frozenset[int], ...]
    room_busy: tuple[frozenset[int], ...]
    assignments: tuple[Assignment, ...] = ()


@dataclass(frozen=True, slots=True)
class ClinicConfig:
    slots: tuple[str, ...]
    clinicians: tuple[Clinician, ...]
    rooms: tuple[Room, ...]
    requests: tuple[AppointmentRequest, ...]
    waiting_weight: float = 0.08
    defer_penalty: float = 0.8

    def __post_init__(self) -> None:
        if not self.slots:
            raise ValueError("clinic configuration needs at least one time slot")
        if not self.clinicians or not self.rooms:
            raise ValueError("clinic configuration needs at least one clinician and room")
        if not self.requests:
            raise ValueError("clinic configuration needs at least one request")
        if len({item.id for item in self.clinicians}) != len(self.clinicians):
            raise ValueError("clinician IDs must be unique")
        if len({item.id for item in self.rooms}) != len(self.rooms):
            raise ValueError("room IDs must be unique")
        if len({item.id for item in self.requests}) != len(self.requests):
            raise ValueError("request IDs must be unique")
        if self.waiting_weight < 0 or self.defer_penalty < 0:
            raise ValueError("reward weights cannot be negative")
        specialties = {item.specialty for item in self.clinicians}
        missing = {item.specialty for item in self.requests} - specialties
        if missing:
            raise ValueError(f"requests require unavailable specialties: {sorted(missing)}")
        horizon = len(self.slots)
        for request in self.requests:
            if request.latest_slot >= horizon:
                raise ValueError(f"request {request.id}: latest_slot exceeds the configured horizon")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> ClinicConfig:
        reward = data.get("reward") or {}
        if not isinstance(reward, Mapping):
            raise ValueError("reward must be a mapping when provided")
        return cls(
            slots=tuple(str(item) for item in data["slots"]),
            clinicians=tuple(Clinician(**item) for item in data["clinicians"]),
            rooms=tuple(Room(**item) for item in data["rooms"]),
            requests=tuple(AppointmentRequest(**item) for item in data["requests"]),
            waiting_weight=float(reward.get("waiting_weight", 0.08)),
            defer_penalty=float(reward.get("defer_penalty", 0.8)),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> ClinicConfig:
        with Path(path).open("r", encoding="utf-8") as stream:
            data = yaml.safe_load(stream)
        if not isinstance(data, Mapping):
            raise ValueError("clinic YAML must contain a mapping at its root")
        return cls.from_mapping(data)


class ClinicEnvironment:
    name = "clinic"
    is_zero_sum = False

    def __init__(self, config: ClinicConfig) -> None:
        self.config = config
        self._clinician_index = {item.id: index for index, item in enumerate(config.clinicians)}
        self._room_index = {item.id: index for index, item in enumerate(config.rooms)}
        self._request_by_id = {item.id: item for item in config.requests}

    @classmethod
    def from_yaml(cls, path: str | Path) -> ClinicEnvironment:
        return cls(ClinicConfig.from_yaml(path))

    def initial_state(self) -> ClinicState:
        return ClinicState(
            request_index=0,
            clinician_busy=tuple(frozenset() for _ in self.config.clinicians),
            room_busy=tuple(frozenset() for _ in self.config.rooms),
        )

    def current_request(self, state: ClinicState) -> AppointmentRequest | None:
        if state.request_index >= len(self.config.requests):
            return None
        return self.config.requests[state.request_index]

    def legal_actions(self, state: ClinicState) -> Sequence[ClinicAction]:
        request = self.current_request(state)
        if request is None:
            return ()
        actions: list[ClinicAction] = []
        latest_start = min(request.latest_slot, len(self.config.slots) - request.duration)
        for clinician_index, clinician in enumerate(self.config.clinicians):
            if clinician.specialty != request.specialty:
                continue
            for room_index, room in enumerate(self.config.rooms):
                for start in range(request.earliest_slot, latest_start + 1):
                    occupied = set(range(start, start + request.duration))
                    if occupied.isdisjoint(state.clinician_busy[clinician_index]) and occupied.isdisjoint(
                        state.room_busy[room_index]
                    ):
                        actions.append(ClinicAction("schedule", clinician.id, room.id, start))
        # Deferral is always legal, guaranteeing a decision even under overload.
        actions.append(ClinicAction.defer())
        return tuple(actions)

    def next_state(self, state: ClinicState, action: Hashable) -> ClinicState:
        if not isinstance(action, ClinicAction):
            raise ValueError("clinic actions must be ClinicAction instances")
        request = self.current_request(state)
        if request is None:
            raise ValueError("cannot act after every request has been processed")
        if action not in self.legal_actions(state):
            raise ValueError(f"illegal clinic action: {self.action_label(action)}")

        clinician_busy = list(state.clinician_busy)
        room_busy = list(state.room_busy)
        if action.kind == "schedule":
            assert action.clinician_id is not None and action.room_id is not None and action.start_slot is not None
            slots = set(range(action.start_slot, action.start_slot + request.duration))
            clinician_index = self._clinician_index[action.clinician_id]
            room_index = self._room_index[action.room_id]
            clinician_busy[clinician_index] = clinician_busy[clinician_index] | slots
            room_busy[room_index] = room_busy[room_index] | slots

        assignment = Assignment(request.id, action)
        return ClinicState(
            request_index=state.request_index + 1,
            clinician_busy=tuple(clinician_busy),
            room_busy=tuple(room_busy),
            assignments=state.assignments + (assignment,),
        )

    def is_terminal(self, state: ClinicState) -> bool:
        return state.request_index >= len(self.config.requests)

    def current_player(self, state: ClinicState) -> str:
        return SCHEDULER

    def reward_metrics(self, state: ClinicState) -> dict[str, float]:
        total_priority = float(sum(request.priority for request in self.config.requests))
        expected_served_priority = 0.0
        weighted_wait = 0.0
        deferred_priority = 0.0
        scheduled = 0
        for assignment in state.assignments:
            request = self._request_by_id[assignment.request_id]
            if assignment.action.kind == "defer":
                deferred_priority += request.priority
                continue
            scheduled += 1
            expected_served_priority += request.priority * (1.0 - request.no_show_probability)
            assert assignment.action.start_slot is not None
            weighted_wait += request.priority * max(0, assignment.action.start_slot - request.earliest_slot)

        raw_score = (
            expected_served_priority
            - self.config.waiting_weight * weighted_wait
            - self.config.defer_penalty * deferred_priority
        )
        # The denominator is a conservative bound.  Normalization keeps rewards
        # in UCT's expected [-1, 1] range so c has a stable interpretation.
        denominator = max(
            1.0,
            total_priority
            * max(1.0, self.config.defer_penalty, 1.0 + self.config.waiting_weight * len(self.config.slots)),
        )
        normalized = max(-1.0, min(1.0, raw_score / denominator))
        return {
            "scheduled": float(scheduled),
            "deferred": float(len(state.assignments) - scheduled),
            "expected_served_priority": expected_served_priority,
            "weighted_wait": weighted_wait,
            "deferred_priority": deferred_priority,
            "raw_score": raw_score,
            "normalized_reward": normalized,
        }

    def terminal_value(self, state: ClinicState, perspective: Hashable) -> float:
        if not self.is_terminal(state):
            raise ValueError("terminal_value requires a completed schedule")
        if perspective != SCHEDULER:
            raise ValueError("clinic values use the scheduler perspective")
        return self.reward_metrics(state)["normalized_reward"]

    def heuristic_value(self, state: ClinicState, perspective: Hashable) -> float:
        if perspective != SCHEDULER:
            raise ValueError("clinic values use the scheduler perspective")
        # A partial schedule receives credit/cost only for processed requests.
        # Unprocessed requests remain neutral, making this a conservative cutoff.
        return self.reward_metrics(state)["normalized_reward"]

    def state_key(self, state: ClinicState) -> ClinicState:
        return state

    def action_label(self, action: Hashable) -> str:
        if not isinstance(action, ClinicAction):
            return str(action)
        if action.kind == "defer":
            return "defer"
        assert action.start_slot is not None
        return f"{action.clinician_id} / {action.room_id} / {self.config.slots[action.start_slot]}"

    def greedy_action(self, state: ClinicState) -> ClinicAction:
        """Earliest feasible action baseline; defers only when necessary."""

        actions = list(self.legal_actions(state))
        scheduled = [action for action in actions if action.kind == "schedule"]
        if not scheduled:
            return ClinicAction.defer()
        return min(
            scheduled,
            key=lambda action: (action.start_slot or 0, action.clinician_id or "", action.room_id or ""),
        )

    def schedule_rows(self, state: ClinicState) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for assignment in state.assignments:
            request = self._request_by_id[assignment.request_id]
            action = assignment.action
            rows.append(
                {
                    "request": request.id,
                    "priority": request.priority,
                    "specialty": request.specialty,
                    "status": "deferred" if action.kind == "defer" else "scheduled",
                    "clinician": action.clinician_id or "-",
                    "room": action.room_id or "-",
                    "start": self.config.slots[action.start_slot] if action.start_slot is not None else "-",
                    "duration_slots": request.duration,
                    "expected_attendance": 1.0 - request.no_show_probability,
                }
            )
        return rows
