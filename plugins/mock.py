"""Dependency-free mock RobotPlugin matching the public OracleBackend contract for fast unit tests."""
from __future__ import annotations

import copy
from typing import Any

from orchestrator.contracts import ErrorInfo, ToolResult, ToolSpec


def default_oracle_tool_specs(*, include_release: bool = False) -> list[ToolSpec]:
    """Return canonical tool specs matching so101-oracle-backend@234b140."""
    empty = {"type": "object", "properties": {}, "additionalProperties": False}
    region_dest = {
        "type": "object",
        "properties": {"kind": {"const": "region"}, "region": {"type": "string"}},
        "required": ["kind", "region"],
        "additionalProperties": False,
    }
    object_dest = {
        "type": "object",
        "properties": {"kind": {"const": "object"}, "object_id": {"type": "string"}},
        "required": ["kind", "object_id"],
        "additionalProperties": False,
    }
    relative_dest = {
        "type": "object",
        "properties": {
            "kind": {"const": "relative"},
            "object_id": {"type": "string"},
            "relation": {"enum": ["left_of"]},
        },
        "required": ["kind", "object_id", "relation"],
        "additionalProperties": False,
    }
    place_destination = {"oneOf": [region_dest, object_dest, relative_dest]}
    specs = [
        ToolSpec(
            name="observe",
            description="Read current full world state.",
            input_schema=empty,
        ),
        ToolSpec(
            name="pick",
            description="Physically grasp one uniquely resolved object and leave it held.",
            input_schema={
                "type": "object",
                "properties": {"target": {"type": "string"}},
                "required": ["target"],
                "additionalProperties": False,
            },
            preconditions=("gripper must be empty",),
            errors=("OBJECT_NOT_FOUND", "AMBIGUOUS_TARGET", "GRIPPER_OCCUPIED", "TARGET_UNREACHABLE", "GRASP_FAILED"),
        ),
        ToolSpec(
            name="place",
            description="Place a held object in a free region, container, or left_of another object.",
            input_schema={
                "type": "object",
                "properties": {"destination": place_destination},
                "required": ["destination"],
                "additionalProperties": False,
            },
            preconditions=("gripper must hold an object",),
            errors=(
                "GRIPPER_EMPTY",
                "NO_FREE_SPACE",
                "TARGET_UNREACHABLE",
                "OBJECT_LOST",
                "PLACEMENT_FAILED",
                "UNSTABLE_PLACEMENT",
                "UNSUPPORTED_OPERATION",
            ),
        ),
        ToolSpec(
            name="verify",
            description="Evaluate a structured goal using current oracle state.",
            input_schema={
                "type": "object",
                "properties": {"predicate": {"type": "object"}},
                "required": ["predicate"],
                "additionalProperties": False,
            },
            errors=("INVALID_ARGUMENT",),
        ),
    ]
    if include_release:
        specs.append(
            ToolSpec(
                name="release",
                description="Open the gripper and release the held object in place.",
                input_schema=empty,
                preconditions=("gripper must hold an object",),
                errors=("GRIPPER_EMPTY", "RELEASE_FAILED"),
            )
        )
    return specs


class MockOraclePlugin:
    """In-memory deterministic simulator stub implementing RobotPlugin."""

    def __init__(
        self,
        *,
        seed: int = 0,
        initial_region: str = "center",
        fail_pick_attempts: set[int] | None = None,
        fail_place_object_lost_attempts: set[int] | None = None,
        fail_observe_after_step: int | None = None,
        verify_status_override: str | None = None,
        keep_holding_after_place: bool = False,
        enable_release: bool = False,
        extra_objects: list[dict[str, Any]] | None = None,
    ) -> None:
        self.seed = seed
        self.closed = False
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.motion_calls: list[tuple[str, dict[str, Any]]] = []
        self._action_seq = 0
        self._pick_count = 0
        self._place_count = 0
        self._fail_pick_attempts = set(fail_pick_attempts or ())
        self._fail_place_object_lost_attempts = set(fail_place_object_lost_attempts or ())
        self._fail_observe_after_step = fail_observe_after_step
        self._verify_status_override = verify_status_override
        self._keep_holding_after_place = keep_holding_after_place
        self._enable_release = enable_release
        self._sim_time_s = 0.0
        self._held_object_id: str | None = None
        self._gripper: str = "open"
        self._objects: dict[str, dict[str, Any]] = {
            "red_cube_01": {
                "id": "red_cube_01",
                "name": "red cube",
                "kind": "cube",
                "color": "red",
                "region": initial_region,
                "held": False,
                "stable": True,
                "position_m": [0.22, 0.0, 0.02],
            },
            "green_cube_01": {
                "id": "green_cube_01",
                "name": "green cube",
                "kind": "cube",
                "color": "green",
                "region": "right",
                "held": False,
                "stable": True,
                "position_m": [0.22, -0.10, 0.02],
            },
            "blue_cube_01": {
                "id": "blue_cube_01",
                "name": "blue cube",
                "kind": "cube",
                "color": "blue",
                "region": "center",
                "held": False,
                "stable": True,
                "position_m": [0.20, 0.05, 0.02],
            },
            "yellow_cube_01": {
                "id": "yellow_cube_01",
                "name": "yellow cube",
                "kind": "cube",
                "color": "yellow",
                "region": "center",
                "held": False,
                "stable": True,
                "position_m": [0.25, 0.05, 0.02],
            },
        }
        for obj in extra_objects or ():
            obj_copy = copy.deepcopy(obj)
            self._objects[obj_copy["id"]] = obj_copy

    def list_tools(self) -> list[ToolSpec]:
        return default_oracle_tool_specs(include_release=self._enable_release)

    def _next_action_id(self) -> str:
        self._action_seq += 1
        return f"mock-{self._action_seq:04d}"

    def _snapshot(self) -> dict[str, Any]:
        return {
            "api_version": "1.0",
            "backend": "mock_oracle",
            "perception": "oracle",
            "sim_time_s": round(self._sim_time_s, 3),
            "gripper": self._gripper,
            "held_object_id": self._held_object_id,
            "objects": copy.deepcopy(list(self._objects.values())),
        }

    def _eval_predicate(self, predicate: dict[str, Any]) -> tuple[bool, str]:
        if self._verify_status_override is not None:
            return (self._verify_status_override == "satisfied"), self._verify_status_override

        if "all" in predicate:
            statuses = [self._eval_predicate(child) for child in predicate["all"]]
            if any(st == "unknown" for _, st in statuses):
                return False, "unknown"
            ok = all(flag for flag, _ in statuses)
            return ok, ("satisfied" if ok else "unsatisfied")

        kind = predicate.get("predicate")
        if kind == "in_region":
            obj = self._objects.get(predicate.get("object", ""))
            ok = bool(obj is not None and obj.get("region") == predicate.get("region"))
            return ok, ("satisfied" if ok else "unsatisfied")
        if kind == "gripper_empty":
            ok = self._held_object_id is None and self._gripper != "holding"
            return ok, ("satisfied" if ok else "unsatisfied")
        if kind == "stable":
            obj = self._objects.get(predicate.get("object", ""))
            ok = bool(obj is not None and obj.get("stable") is True and not obj.get("held"))
            return ok, ("satisfied" if ok else "unsatisfied")
        return False, "unknown"

    def invoke_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        self.calls.append((name, copy.deepcopy(arguments)))
        action_id = self._next_action_id()

        if name == "observe":
            if self._fail_observe_after_step is not None and len(self.motion_calls) >= self._fail_observe_after_step:
                return ToolResult(
                    action_id=action_id,
                    tool="observe",
                    success=False,
                    status="failed",
                    duration_ms=1.0,
                    error=ErrorInfo(code="SIMULATION_ERROR", message="synthetic observe unavailable", retryable=True),
                )
            snap = self._snapshot()
            return ToolResult(
                action_id=action_id,
                tool="observe",
                success=True,
                status="completed",
                duration_ms=0.5,
                state_after=snap,
                output=snap,
            )

        if name == "verify":
            ok, status = self._eval_predicate(arguments["predicate"])
            return ToolResult(
                action_id=action_id,
                tool="verify",
                success=True,
                status="completed",
                duration_ms=0.5,
                output={"success": ok, "status": status},
            )

        self.motion_calls.append((name, copy.deepcopy(arguments)))
        before = self._snapshot()
        self._sim_time_s += 1.0

        if name == "pick":
            self._pick_count += 1
            target = arguments["target"]
            if self._held_object_id is not None:
                return ToolResult(
                    action_id=action_id,
                    tool="pick",
                    success=False,
                    status="failed",
                    duration_ms=2.0,
                    state_before=before,
                    state_after=self._snapshot(),
                    error=ErrorInfo(code="GRIPPER_OCCUPIED", message="gripper already holding an object", retryable=False),
                )
            if target not in self._objects:
                return ToolResult(
                    action_id=action_id,
                    tool="pick",
                    success=False,
                    status="failed",
                    duration_ms=2.0,
                    state_before=before,
                    state_after=self._snapshot(),
                    error=ErrorInfo(code="OBJECT_NOT_FOUND", message=f"unknown object {target}", retryable=False),
                )
            if self._pick_count in self._fail_pick_attempts:
                return ToolResult(
                    action_id=action_id,
                    tool="pick",
                    success=False,
                    status="failed",
                    duration_ms=2.0,
                    state_before=before,
                    state_after=self._snapshot(),
                    error=ErrorInfo(code="GRASP_FAILED", message="synthetic mock grasp failure", retryable=True),
                )
            self._held_object_id = target
            self._gripper = "holding"
            self._objects[target]["held"] = True
            self._objects[target]["stable"] = False
            after = self._snapshot()
            return ToolResult(
                action_id=action_id,
                tool="pick",
                success=True,
                status="completed",
                duration_ms=2.0,
                state_before=before,
                state_after=after,
                output={"held_object_id": target},
            )

        if name == "release":
            if self._held_object_id is None:
                return ToolResult(
                    action_id=action_id,
                    tool="release",
                    success=False,
                    status="failed",
                    duration_ms=2.0,
                    state_before=before,
                    state_after=self._snapshot(),
                    error=ErrorInfo(code="GRIPPER_EMPTY", message="release requires a held object", retryable=False),
                )
            obj_id = self._held_object_id
            self._held_object_id = None
            self._gripper = "open"
            self._objects[obj_id]["held"] = False
            self._objects[obj_id]["stable"] = True
            after = self._snapshot()
            return ToolResult(
                action_id=action_id,
                tool="release",
                success=True,
                status="completed",
                duration_ms=2.0,
                state_before=before,
                state_after=after,
                output={"object_id": obj_id},
            )

        if name == "place":
            self._place_count += 1
            if self._held_object_id is None:
                return ToolResult(
                    action_id=action_id,
                    tool="place",
                    success=False,
                    status="failed",
                    duration_ms=2.0,
                    state_before=before,
                    state_after=self._snapshot(),
                    error=ErrorInfo(code="GRIPPER_EMPTY", message="cannot place without held object", retryable=False),
                )
            obj_id = self._held_object_id
            if self._place_count in self._fail_place_object_lost_attempts:
                # Simulate physical drop in place (matches OracleBackend: retryable=False!).
                self._held_object_id = None
                self._gripper = "open"
                self._objects[obj_id]["held"] = False
                self._objects[obj_id]["stable"] = True
                return ToolResult(
                    action_id=action_id,
                    tool="place",
                    success=False,
                    status="failed",
                    duration_ms=2.0,
                    state_before=before,
                    state_after=self._snapshot(),
                    error=ErrorInfo(
                        code="OBJECT_LOST",
                        message="object was lost during transfer",
                        retryable=False,
                    ),
                )
            dest = arguments["destination"]
            if dest.get("kind") == "region":
                self._objects[obj_id]["region"] = dest["region"]
            if not self._keep_holding_after_place:
                self._held_object_id = None
                self._gripper = "open"
                self._objects[obj_id]["held"] = False
                self._objects[obj_id]["stable"] = True
            after = self._snapshot()
            return ToolResult(
                action_id=action_id,
                tool="place",
                success=True,
                status="completed",
                duration_ms=2.0,
                state_before=before,
                state_after=after,
                output={"placed_object_id": obj_id, "destination": dest},
            )

        return ToolResult(
            action_id=action_id,
            tool=name,
            success=False,
            status="failed",
            duration_ms=1.0,
            error=ErrorInfo(code="UNSUPPORTED_OPERATION", message=f"unknown tool {name}", retryable=False),
        )

    def close(self) -> None:
        self.closed = True
