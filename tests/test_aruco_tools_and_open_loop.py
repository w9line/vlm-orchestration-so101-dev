"""Tests for open-tool VLM loop, demo server ArUco mode, and ArucoToolsPluginAdapter."""
from __future__ import annotations

import base64
import io
import json
import threading
import urllib.error
import urllib.request
from typing import Any

import pytest

import demo.server as demo_server
from demo.server import create_server
from orchestrator.contracts import ErrorInfo, RobotPlugin, ToolResult, ToolSpec
from orchestrator.open_tool_loop import (
    OpenToolLimits,
    OpenToolVLMClient,
    _parse_goal_json,
    _verify_open_tool_finish,
    extract_aruco_goal,
    extract_aruco_goals,
    run_open_tool_loop,
)
from orchestrator.planners.vlm import VLMConfig


class _FakeArucoPlugin(RobotPlugin):
    """Deterministic in-memory stand-in matching ArucoToolsPluginAdapter tool schemas."""

    def __init__(self, *, fail_picks: set[int] | None = None) -> None:
        self._fail_picks = set(fail_picks or ())
        self._pick_calls = 0
        self.calibrated = False
        self.held: str | None = None
        self.placed_in_box = False
        self.last_placed_object: str | None = None
        self.zone_placements: dict[str, str] = {}
        self.stack_placements: dict[str, str] = {}
        self.motion_calls: list[tuple[str, dict[str, Any]]] = []
        self._rgb_b64 = base64.b64encode(bytes([120, 40, 40] * 16)).decode("ascii")

    def list_tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="calibrate",
                description="Calibrate ArUco board",
                input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            ),
            ToolSpec(
                name="observe",
                description="Observe scene",
                input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            ),
            ToolSpec(
                name="pick",
                description="Pick cube",
                input_schema={
                    "type": "object",
                    "properties": {"object_id": {"type": "string", "enum": ["red", "green", "blue", "yellow"]}},
                    "required": ["object_id"],
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                name="place",
                description="Place into box or onto support cube",
                input_schema={
                    "type": "object",
                    "properties": {"target_id": {"type": "string", "enum": ["box", "red", "green", "blue", "yellow"]}},
                    "required": ["target_id"],
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                name="place_left",
                description="Place held cube in left zone",
                input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            ),
            ToolSpec(
                name="place_center",
                description="Place held cube in center zone",
                input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            ),
            ToolSpec(
                name="place_right",
                description="Place held cube in right zone",
                input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            ),
            ToolSpec(
                name="verify_placement",
                description="[verification] Verify last placed cube in box",
                input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            ),
            ToolSpec(
                name="verify_zone",
                description="[verification] Verify cube in zone",
                input_schema={
                    "type": "object",
                    "properties": {
                        "object_id": {"type": "string", "enum": ["red", "green", "blue", "yellow"]},
                        "zone_id": {"type": "string", "enum": ["left", "center", "right"]},
                    },
                    "required": ["object_id", "zone_id"],
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                name="verify_stack",
                description="[verification] Verify upper cube stacked on support cube",
                input_schema={
                    "type": "object",
                    "properties": {
                        "object_id": {"type": "string", "enum": ["red", "green", "blue", "yellow"]},
                        "support_id": {"type": "string", "enum": ["red", "green", "blue", "yellow"]},
                    },
                    "required": ["object_id", "support_id"],
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                name="get_frame",
                description="Capture camera RGB",
                input_schema={
                    "type": "object",
                    "properties": {"camera": {"type": "string", "enum": ["front", "wrist"]}},
                    "required": ["camera"],
                    "additionalProperties": False,
                },
            ),
        ]

    def _obs_dict(self) -> dict[str, Any]:
        return {
            "sim_time_s": 1.25,
            "calibrated": self.calibrated,
            "gripper": "holding" if self.held else "open",
            "gripper_released": self.held is None,
            "held_object_id": self.held,
            "objects": [
                {
                    "id": "red",
                    "color": "red",
                    "kind": "cube",
                    "region": "box" if self.placed_in_box else "table",
                    "held": self.held == "red",
                    "stable": True,
                }
            ],
        }

    def invoke_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        def _ok(output: dict[str, Any]) -> ToolResult:
            return ToolResult(action_id=f"fake_{name}", tool=name, status="completed", success=True, output=output, duration_ms=1.0)

        def _err(code: str, msg: str, *, retryable: bool = True) -> ToolResult:
            return ToolResult(
                action_id=f"fake_{name}",
                tool=name,
                status="failed",
                success=False,
                error=ErrorInfo(code=code, message=msg, retryable=retryable),
                duration_ms=1.0,
            )

        if name not in {"observe", "get_frame", "verify_placement", "verify_zone", "verify_stack"}:
            self.motion_calls.append((name, dict(arguments)))
        if name == "observe":
            return _ok(self._obs_dict())
        if name == "get_frame":
            return _ok(
                {
                    "camera": arguments.get("camera", "front"),
                    "width": 4,
                    "height": 4,
                    "encoding": "rgb8/base64",
                    "data_base64": self._rgb_b64,
                }
            )
        if name == "calibrate":
            self.calibrated = True
            return _ok({"calibrated": True, "reprojection_error_px": 0.65})
        if name == "pick":
            self._pick_calls += 1
            if self._pick_calls in self._fail_picks:
                return _err("GRASP_FAILED", "Cube slipped", retryable=True)
            self.held = str(arguments["object_id"])
            return _ok({"picked": self.held})
        if name == "place":
            if self.held is None:
                return _err("NOT_HOLDING", "Nothing held", retryable=True)
            placed = self.held
            target = str(arguments["target_id"])
            self.held = None
            self.last_placed_object = placed
            if target == "box":
                self.placed_in_box = True
                return _ok({"placement_verified": True, "object_id": placed, "target_id": "box"})
            self.stack_placements[placed] = target
            return _ok({"placement_verified": True, "object_id": placed, "target_id": target, "relation": "cube_on_cube"})
        if name in {"place_left", "place_center", "place_right"}:
            if self.held is None:
                return _err("NOT_HOLDING", "Nothing held", retryable=True)
            zone = name.split("_", 1)[1]
            placed = self.held
            self.held = None
            self.zone_placements[placed] = zone
            return _ok({"placement_verified": True, "object_id": placed, "zone_id": zone})
        if name == "verify_placement":
            if not self.placed_in_box or self.last_placed_object is None:
                return _err("PLACEMENT_FAILED", "no_recent_placement_to_verify", retryable=False)
            return _ok({"placement_verified": True, "object_id": self.last_placed_object, "reason": "stable_inside_safe_region"})
        if name == "verify_zone":
            obj_id = str(arguments["object_id"])
            zone_id = str(arguments["zone_id"])
            if self.zone_placements.get(obj_id) == zone_id:
                return _ok({"placement_verified": True, "object_id": obj_id, "zone_id": zone_id, "reason": "stable_rgb_object_inside_table_zone"})
            return _err("PLACEMENT_FAILED", "placed_object_outside_zone", retryable=False)
        if name == "verify_stack":
            obj_id = str(arguments["object_id"])
            sup_id = str(arguments["support_id"])
            if self.stack_placements.get(obj_id) == sup_id:
                return _ok({"placement_verified": True, "object_id": obj_id, "support_id": sup_id, "reason": "stable_over_support"})
            return _err("PLACEMENT_FAILED", "upper_not_over_support", retryable=False)
        return _err("UNKNOWN_TOOL", name, retryable=False)

    def admin_reset(self, *, seed: int = 0, scenario: str = "tabletop") -> None:
        self.calibrated = False
        self.held = None
        self.placed_in_box = False

    def close(self) -> None:
        return


def _resp(obj: dict[str, Any]) -> dict[str, Any]:
    return {
        "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(obj)}}],
        "usage": {"prompt_tokens": 40, "completion_tokens": 15, "total_tokens": 55, "cost": 0.01},
    }


def test_open_tool_loop_completes_calibrate_pick_place_with_validation_recovery() -> None:
    plugin = _FakeArucoPlugin()
    decisions = iter(
        [
            {"type": "tool_call", "tool": "calibrate", "arguments": {}, "rationale": "calibrate board first"},
            {"type": "tool_call", "tool": "pick", "arguments": {"object_id": "purple"}, "rationale": "bad enum test"},
            {"type": "tool_call", "tool": "pick", "arguments": {"object_id": "red"}, "rationale": "pick red cube"},
            {"type": "tool_call", "tool": "place", "arguments": {"target_id": "box"}, "rationale": "place in box"},
            {"type": "finish", "success": True, "reason": "goal_satisfied", "summary": "Red cube placed in box"},
        ]
    )

    def _transport(_url: str, _payload: dict[str, Any], _headers: dict[str, str], _timeout: float) -> dict[str, Any]:
        return _resp(next(decisions))

    client = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="front"),
        transport=_transport,
    )
    events: list[dict[str, Any]] = []
    result = run_open_tool_loop(
        instruction="Положи красный кубик в зелёную коробку",
        client=client,
        plugin=plugin,
        limits=OpenToolLimits(max_actions=10, max_pick_attempts=5, timeout_s=30.0),
        on_event=events.append,
    )

    assert result.success is True
    assert result.reason == "goal_satisfied"
    assert result.final_verify["goal_satisfied"] is True
    assert result.final_verify["source"] == "verify_placement"
    assert result.final_verify["verified_object"] == "red"
    assert plugin.calibrated is True
    assert plugin.placed_in_box is True
    step_events = [e for e in events if e.get("event_type") == "step"]
    assert any(e.get("status") == "rejected" for e in step_events)
    assert any(e.get("event_type") == "verify_check" and e["verify"]["goal_satisfied"] is True for e in events)
    assert len(client.call_history) == 5


def test_open_tool_loop_rejects_fake_finish_with_zero_motions() -> None:
    plugin = _FakeArucoPlugin()

    def _transport(_url: str, _payload: dict[str, Any], _headers: dict[str, str], _timeout: float) -> dict[str, Any]:
        return _resp({"type": "finish", "success": True, "reason": "goal_satisfied", "summary": "Already done!"})

    client = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
        transport=_transport,
    )
    events: list[dict[str, Any]] = []
    result = run_open_tool_loop(
        instruction="Положи красный кубик в зелёную коробку",
        client=client,
        plugin=plugin,
        limits=OpenToolLimits(max_actions=10, max_pick_attempts=5, timeout_s=30.0),
        on_event=events.append,
    )

    assert result.success is False
    assert result.reason == "unverified_finish"
    assert result.steps_executed == 0
    assert result.final_verify["goal_satisfied"] is False
    assert result.final_verify["status"] == "unverified"
    assert result.final_report.status == "stopped"
    assert any(e.get("event_type") == "verify_check" and e["verify"]["goal_satisfied"] is False for e in events)


def test_open_tool_loop_rejects_finish_when_cube_remains_on_table_or_wrong_color() -> None:
    # Case A: calibrate only, cube remains on table -> verify_placement fails
    plugin_a = _FakeArucoPlugin()
    decisions_a = iter(
        [
            {"type": "tool_call", "tool": "calibrate", "arguments": {}, "rationale": "cal"},
            {"type": "finish", "success": True, "reason": "goal_satisfied", "summary": "Claimed success"},
        ]
    )
    client_a = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
        transport=lambda *_a: _resp(next(decisions_a)),
    )
    res_a = run_open_tool_loop(
        instruction="Положи красный кубик в зелёную коробку",
        client=client_a,
        plugin=plugin_a,
        limits=OpenToolLimits(max_actions=5, max_pick_attempts=2, timeout_s=30.0),
    )
    assert res_a.success is False
    assert res_a.reason == "unverified_finish"
    assert res_a.final_verify["goal_satisfied"] is False

    # Case B: wrong cube ("blue") placed when "red" was requested
    plugin_b = _FakeArucoPlugin()
    decisions_b = iter(
        [
            {"type": "tool_call", "tool": "calibrate", "arguments": {}, "rationale": "cal"},
            {"type": "tool_call", "tool": "pick", "arguments": {"object_id": "blue"}, "rationale": "wrong cube"},
            {"type": "tool_call", "tool": "place", "arguments": {"target_id": "box"}, "rationale": "place blue"},
            {"type": "finish", "success": True, "reason": "goal_satisfied", "summary": "Placed"},
        ]
    )
    client_b = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
        transport=lambda *_a: _resp(next(decisions_b)),
    )
    res_b = run_open_tool_loop(
        instruction="Положи красный кубик в зелёную коробку",
        client=client_b,
        plugin=plugin_b,
        limits=OpenToolLimits(max_actions=6, max_pick_attempts=2, timeout_s=30.0),
    )
    assert res_b.success is False
    assert res_b.reason == "unverified_finish"
    assert res_b.final_verify["goal_satisfied"] is False
    assert res_b.final_verify["expected_object"] == "red"
    assert res_b.final_verify["verified_object"] == "blue"


def test_open_tool_loop_rejects_unavailable_observe_and_missing_held_object_id() -> None:
    plugin = _FakeArucoPlugin()
    plugin.calibrated = True
    plugin.placed_in_box = True
    plugin.last_placed_object = "red"
    allowed_map = {s.name: s for s in plugin.list_tools() if s.name != "get_frame"}

    # Direct check: fresh_obs=None must NOT pass even when verify_placement=True
    ok_none, reason_none, info_none = _verify_open_tool_finish(
        instruction="Положи красный кубик в зелёную коробку",
        plugin=plugin,
        allowed_map=allowed_map,
        actions_executed=3,
        fresh_obs=None,
    )
    assert ok_none is False
    assert reason_none == "unverified_finish"
    assert info_none["goal_satisfied"] is False
    assert info_none["status"] == "unverified"

    # Direct check: fresh_obs={} (missing held_object_id) must NOT pass even when verify_placement=True
    ok_empty, reason_empty, info_empty = _verify_open_tool_finish(
        instruction="Положи красный кубик в зелёную коробку",
        plugin=plugin,
        allowed_map=allowed_map,
        actions_executed=3,
        fresh_obs={},
    )
    assert ok_empty is False
    assert reason_empty == "unverified_finish"
    assert info_empty["goal_satisfied"] is False
    assert info_empty["status"] == "unverified"

    # Direct check: gripper_released=False must NOT pass even when held_object_id is None and verify_placement=True
    ok_held, reason_held, info_held = _verify_open_tool_finish(
        instruction="Положи красный кубик в зелёную коробку",
        plugin=plugin,
        allowed_map=allowed_map,
        actions_executed=3,
        fresh_obs={"held_object_id": None, "gripper_released": False},
    )
    assert ok_held is False
    assert reason_held == "unverified_finish"
    assert info_held["goal_satisfied"] is False

    # Direct check: missing gripper_released field must NOT pass even when held_object_id is None and verify_placement=True
    ok_missing_rel, reason_missing_rel, info_missing_rel = _verify_open_tool_finish(
        instruction="Положи красный кубик в зелёную коробку",
        plugin=plugin,
        allowed_map=allowed_map,
        actions_executed=3,
        fresh_obs={"held_object_id": None},
    )
    assert ok_missing_rel is False
    assert reason_missing_rel == "unverified_finish"
    assert info_missing_rel["goal_satisfied"] is False
    assert "gripper_released" in info_missing_rel["detail"]

    # End-to-end loop check: observe fails on the final verification call -> stays unverified
    class _FailFinalObservePlugin(_FakeArucoPlugin):
        def __init__(self) -> None:
            super().__init__()
            self._obs_calls = 0

        def invoke_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
            if name == "observe":
                self._obs_calls += 1
                if self._obs_calls >= 5:
                    return ToolResult(
                        action_id="fake_obs_fail",
                        tool="observe",
                        status="failed",
                        success=False,
                        error=ErrorInfo(code="OBSERVE_FAILED", message="camera offline", retryable=True),
                        duration_ms=1.0,
                    )
            return super().invoke_tool(name, arguments)

    flaky_plugin = _FailFinalObservePlugin()
    decisions = iter(
        [
            {"type": "tool_call", "tool": "calibrate", "arguments": {}, "rationale": "cal"},
            {"type": "tool_call", "tool": "pick", "arguments": {"object_id": "red"}, "rationale": "pick"},
            {"type": "tool_call", "tool": "place", "arguments": {"target_id": "box"}, "rationale": "place"},
            {"type": "finish", "success": True, "reason": "goal_satisfied", "summary": "done"},
        ]
    )
    client = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
        transport=lambda *_a: _resp(next(decisions)),
    )
    res = run_open_tool_loop(
        instruction="Положи красный кубик в зелёную коробку",
        client=client,
        plugin=flaky_plugin,
        limits=OpenToolLimits(max_actions=8, max_pick_attempts=3, timeout_s=30.0),
    )
    assert res.success is False
    assert res.reason == "unverified_finish"
    assert res.final_verify["goal_satisfied"] is False


def test_open_tool_loop_blocks_negated_instructions_with_zero_motions() -> None:
    assert extract_aruco_goal("Do not put the red cube in the box") == (None, None)
    assert extract_aruco_goal("Don't move red cube to box") == (None, None)
    assert extract_aruco_goal("Не клади красный кубик в зелёную коробку") == (None, None)
    assert extract_aruco_goal("Не трогай красный кубик") == (None, None)
    assert extract_aruco_goal("Положи красный кубик в зелёную коробку") == ("red", "box")

    for cmd in ("Do not put the red cube in the box", "Не клади красный кубик в зелёную коробку"):
        plugin = _FakeArucoPlugin()
        transport_called = False

        def _transport(*_a: Any) -> dict[str, Any]:
            nonlocal transport_called
            transport_called = True
            return _resp({"type": "tool_call", "tool": "pick", "arguments": {"object_id": "red"}, "rationale": "oops"})

        client = OpenToolVLMClient(
            VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
            transport=_transport,
        )
        res = run_open_tool_loop(
            instruction=cmd,
            client=client,
            plugin=plugin,
            limits=OpenToolLimits(max_actions=8, max_pick_attempts=3, timeout_s=30.0),
        )
        assert res.success is False
        assert res.reason == "negated_instruction"
        assert res.steps_executed == 0
        assert res.pick_attempts == 0
        assert res.final_verify["goal_satisfied"] is False
        assert res.final_report.status == "stopped"
        assert transport_called is False


def test_open_tool_loop_verifies_zone_and_rejects_wrong_zone() -> None:
    assert extract_aruco_goal("Положи красный кубик в левую зону (place_left)") == ("red", "left")
    assert extract_aruco_goal("перениси желтый куб вправо") == ("yellow", "right")
    assert extract_aruco_goal("перенеси синий куб налево") == ("blue", "left")
    assert extract_aruco_goal("поставь зеленый кубик по центру") == ("green", "center")
    assert extract_aruco_goal("Put yellow cube in right zone") == ("yellow", "right")
    assert extract_aruco_goal("Не клади красный кубик в левую зону") == (None, None)

    # Correct zone: red -> left
    plugin_ok = _FakeArucoPlugin()
    decisions_ok = iter(
        [
            {"type": "tool_call", "tool": "calibrate", "arguments": {}, "rationale": "cal"},
            {"type": "tool_call", "tool": "pick", "arguments": {"object_id": "red"}, "rationale": "pick"},
            {"type": "tool_call", "tool": "place_left", "arguments": {}, "rationale": "place left"},
            {"type": "finish", "success": True, "reason": "goal_satisfied", "summary": "done"},
        ]
    )
    client_ok = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
        transport=lambda *_a: _resp(next(decisions_ok)),
    )
    res_ok = run_open_tool_loop(
        instruction="Положи красный кубик в левую зону (place_left)",
        client=client_ok,
        plugin=plugin_ok,
        limits=OpenToolLimits(max_actions=8, max_pick_attempts=3, timeout_s=30.0),
    )
    assert res_ok.success is True
    assert res_ok.reason == "goal_satisfied"
    assert res_ok.final_verify["goal_satisfied"] is True
    assert res_ok.final_verify["source"] == "verify_zone"
    assert res_ok.final_verify["verified_zone"] == "left"

    # Wrong zone: asked left, model placed in right -> MUST NOT be green
    plugin_wrong = _FakeArucoPlugin()
    decisions_wrong = iter(
        [
            {"type": "tool_call", "tool": "calibrate", "arguments": {}, "rationale": "cal"},
            {"type": "tool_call", "tool": "pick", "arguments": {"object_id": "red"}, "rationale": "pick"},
            {"type": "tool_call", "tool": "place_right", "arguments": {}, "rationale": "wrong zone"},
            {"type": "finish", "success": True, "reason": "goal_satisfied", "summary": "done"},
        ]
    )
    client_wrong = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
        transport=lambda *_a: _resp(next(decisions_wrong)),
    )
    res_wrong = run_open_tool_loop(
        instruction="Положи красный кубик в левую зону (place_left)",
        client=client_wrong,
        plugin=plugin_wrong,
        limits=OpenToolLimits(max_actions=8, max_pick_attempts=3, timeout_s=30.0),
    )
    assert res_wrong.success is False
    assert res_wrong.reason == "unverified_finish"
    assert res_wrong.final_verify["goal_satisfied"] is False
    assert res_wrong.final_verify["source"] == "verify_zone"


def test_open_tool_loop_verifies_stack_and_rejects_wrong_support() -> None:
    assert extract_aruco_goal("Поставь красный кубик на синий кубик") == ("red", "stack:blue")
    assert extract_aruco_goal("Stack green cube on top of yellow cube") == ("green", "stack:yellow")
    assert extract_aruco_goal("Do not stack red cube on blue cube") == (None, None)

    # Correct stack: red on blue
    plugin_ok = _FakeArucoPlugin()
    decisions_ok = iter(
        [
            {"type": "tool_call", "tool": "calibrate", "arguments": {}, "rationale": "cal"},
            {"type": "tool_call", "tool": "pick", "arguments": {"object_id": "red"}, "rationale": "pick"},
            {"type": "tool_call", "tool": "place", "arguments": {"target_id": "blue"}, "rationale": "stack on blue"},
            {"type": "finish", "success": True, "reason": "goal_satisfied", "summary": "stacked"},
        ]
    )
    client_ok = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
        transport=lambda *_a: _resp(next(decisions_ok)),
    )
    res_ok = run_open_tool_loop(
        instruction="Поставь красный кубик на синий кубик",
        client=client_ok,
        plugin=plugin_ok,
        limits=OpenToolLimits(max_actions=8, max_pick_attempts=3, timeout_s=30.0),
    )
    assert res_ok.success is True
    assert res_ok.reason == "goal_satisfied"
    assert res_ok.final_verify["goal_satisfied"] is True
    assert res_ok.final_verify["source"] == "verify_stack"
    assert res_ok.final_verify["verified_object"] == "red"
    assert res_ok.final_verify["verified_support"] == "blue"

    # Wrong support: asked red on blue, model placed red on yellow -> MUST NOT be green
    plugin_wrong = _FakeArucoPlugin()
    decisions_wrong = iter(
        [
            {"type": "tool_call", "tool": "calibrate", "arguments": {}, "rationale": "cal"},
            {"type": "tool_call", "tool": "pick", "arguments": {"object_id": "red"}, "rationale": "pick"},
            {"type": "tool_call", "tool": "place", "arguments": {"target_id": "yellow"}, "rationale": "wrong support"},
            {"type": "finish", "success": True, "reason": "goal_satisfied", "summary": "stacked"},
        ]
    )
    client_wrong = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
        transport=lambda *_a: _resp(next(decisions_wrong)),
    )
    res_wrong = run_open_tool_loop(
        instruction="Поставь красный кубик на синий кубик",
        client=client_wrong,
        plugin=plugin_wrong,
        limits=OpenToolLimits(max_actions=8, max_pick_attempts=3, timeout_s=30.0),
    )
    assert res_wrong.success is False
    assert res_wrong.reason == "unverified_finish"
    assert res_wrong.final_verify["goal_satisfied"] is False
    assert res_wrong.final_verify["source"] == "verify_stack"


def test_open_tool_loop_goal_parse_regressions_prohibition_error_and_substituted_goal() -> None:
    # Regression 1: Prohibition ("Запрещаю перемещать жёлтый кубик вправо") must NOT bypass negation guard
    assert extract_aruco_goal("Запрещаю перемещать жёлтый кубик вправо") == (None, None)
    plugin_forbid = _FakeArucoPlugin()
    called_forbid = False

    def _forbid_transport(*_a: Any) -> dict[str, Any]:
        nonlocal called_forbid
        called_forbid = True
        return _resp({"type": "tool_call", "tool": "pick", "arguments": {"object_id": "yellow"}, "rationale": "bad"})

    client_forbid = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
        transport=_forbid_transport,
    )
    res_forbid = run_open_tool_loop(
        instruction="Запрещаю перемещать жёлтый кубик вправо",
        client=client_forbid,
        plugin=plugin_forbid,
        limits=OpenToolLimits(max_actions=8, max_pick_attempts=3, timeout_s=30.0),
    )
    assert res_forbid.success is False
    assert res_forbid.reason == "negated_instruction"
    assert res_forbid.steps_executed == 0
    assert res_forbid.final_verify["goal_satisfied"] is False
    assert called_forbid is False

    # Regression 2: Parser error (object_id=[]) on "Leave every cube alone" MUST stop before any motion and log failure
    plugin_err = _FakeArucoPlugin()
    events_err: list[dict[str, Any]] = []
    client_err = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
        transport=lambda *_a: _resp({"kind": "other", "object_id": [], "destination": None, "support_id": None, "reason": "bad"}),
    )
    res_err = run_open_tool_loop(
        instruction="Leave every cube alone",
        client=client_err,
        plugin=plugin_err,
        limits=OpenToolLimits(max_actions=8, max_pick_attempts=3, timeout_s=30.0),
        on_event=events_err.append,
    )
    assert res_err.success is False
    assert res_err.reason == "invalid_goal_parse"
    assert res_err.steps_executed == 0
    assert res_err.final_verify["goal_satisfied"] is False
    assert any(
        e.get("event_type") == "role_decision"
        and e.get("role") == "goal_parse"
        and e.get("status") == "failed"
        and e.get("reason") == "invalid_goal_parse"
        for e in events_err
    )

    # Regression 3: Substituted goal from parser (freeform scarlet cube -> parser returns yellow->right) MUST ask confirmation before motion
    plugin_sub = _FakeArucoPlugin()
    events_sub: list[dict[str, Any]] = []
    client_sub = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
        transport=lambda *_a: _resp(
            {"kind": "zone", "object_id": "yellow", "destination": "right", "support_id": None, "reason": "substituted"}
        ),
    )
    res_sub = run_open_tool_loop(
        instruction="Переложи алый кубик подальше вбок",
        client=client_sub,
        plugin=plugin_sub,
        limits=OpenToolLimits(max_actions=8, max_pick_attempts=3, timeout_s=30.0),
        on_event=events_sub.append,
    )
    assert res_sub.success is False
    assert res_sub.reason == "goal_confirmation_required"
    assert res_sub.steps_executed == 0
    assert res_sub.final_verify["goal_satisfied"] is False
    assert res_sub.final_verify["proposed_goal"]["object_id"] == "yellow"

    # Regression 4: Implicit negation caught by goal_parse -> 0 motions
    plugin_neg = _FakeArucoPlugin()
    client_neg = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
        transport=lambda *_a: _resp({"kind": "negated", "object_id": None, "destination": None, "support_id": None, "reason": "leave cubes alone"}),
    )
    res_neg = run_open_tool_loop(
        instruction="Оставь все кубики в покое",
        client=client_neg,
        plugin=plugin_neg,
        limits=OpenToolLimits(max_actions=8, max_pick_attempts=3, timeout_s=30.0),
    )
    assert res_neg.success is False
    assert res_neg.reason == "negated_instruction"
    assert res_neg.steps_executed == 0
    assert res_neg.final_verify["goal_satisfied"] is False


def test_open_tool_loop_strict_single_clause_and_four_table_regressions() -> None:
    # Strict JSON validator rejects contradictory fields, extra keys, and non-string reason
    with pytest.raises(ValueError):
        _parse_goal_json({"kind": "box", "object_id": "red", "destination": "left", "support_id": "blue", "reason": ["bad"]})
    with pytest.raises(ValueError):
        _parse_goal_json({"kind": "box", "object_id": "red", "destination": "box", "support_id": None, "reason": "ok", "extra": 1})
    with pytest.raises(ValueError):
        _parse_goal_json({"kind": "other", "object_id": "red", "destination": None, "support_id": None, "reason": "ok"})

    # All 4 tricky commands must NOT match fast extract_aruco_goal
    tricky_cases = [
        (
            "Оставь жёлтый кубик в покое, даже если он справа",
            {"kind": "negated", "object_id": None, "destination": None, "support_id": None, "reason": "leave alone"},
            "negated_instruction",
        ),
        (
            "Положи кубик справа рядом с жёлтым кубиком",
            {"kind": "zone", "object_id": "yellow", "destination": "right", "support_id": None, "reason": "ambiguous landmark"},
            "goal_confirmation_required",
        ),
        (
            "Положи жёлтый кубик в коробку, затем перенеси его в центр",
            {"kind": "other", "object_id": None, "destination": None, "support_id": None, "reason": "compound_two_step"},
            "goal_confirmation_required",
        ),
        (
            "Leave every cube alone",
            {"kind": "other", "object_id": None, "destination": None, "support_id": None, "reason": "ambiguous"},
            "goal_confirmation_required",
        ),
    ]

    for cmd, parser_reply, expected_reason in tricky_cases:
        assert extract_aruco_goal(cmd) == (None, None), f"fast parser must reject: {cmd}"
        plugin = _FakeArucoPlugin()
        replies = iter(
            [
                parser_reply,
                {"type": "tool_call", "tool": "calibrate", "arguments": {}, "rationale": "should never run"},
                {"type": "tool_call", "tool": "pick", "arguments": {"object_id": "yellow"}, "rationale": "should never run"},
                {"type": "tool_call", "tool": "place_right", "arguments": {}, "rationale": "should never run"},
            ]
        )
        client = OpenToolVLMClient(
            VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
            transport=lambda *_a: _resp(next(replies)),
        )
        res = run_open_tool_loop(
            instruction=cmd,
            client=client,
            plugin=plugin,
            limits=OpenToolLimits(max_actions=8, max_pick_attempts=3, timeout_s=30.0),
        )
        assert res.success is False
        assert res.reason == expected_reason
        assert res.steps_executed == 0
        assert res.final_verify["goal_satisfied"] is False
        assert res.final_report.status == "stopped"
        assert plugin.motion_calls == [], f"no motion tools may run for: {cmd}"


def test_open_tool_loop_multi_step_verifies_all_subtasks_and_rejects_partial() -> None:
    cmd = "перениси синий куб влево а потом красный куб в зеленый контейнер"
    assert extract_aruco_goals(cmd) == [("blue", "left"), ("red", "box")]
    assert extract_aruco_goals(
        "перениси синий куб влево а потом красный куб в зеленый контейнер и зеленый куб вправо"
    ) == [("blue", "left"), ("red", "box"), ("green", "right")]
    # Compound with pronoun or same cube twice must still be rejected
    assert extract_aruco_goals("Положи жёлтый кубик в коробку, затем перенеси его в центр") == []
    assert extract_aruco_goals("Положи красный кубик в коробку, а потом синий кубик в коробку") == []

    # Case A: Both subtasks completed -> independent multi_verifier confirms both
    plugin_ok = _FakeArucoPlugin()
    decisions_ok = iter(
        [
            {"type": "tool_call", "tool": "calibrate", "arguments": {}, "rationale": "cal"},
            {"type": "tool_call", "tool": "pick", "arguments": {"object_id": "blue"}, "rationale": "pick blue"},
            {"type": "tool_call", "tool": "place_left", "arguments": {}, "rationale": "blue -> left"},
            {"type": "tool_call", "tool": "pick", "arguments": {"object_id": "red"}, "rationale": "pick red"},
            {"type": "tool_call", "tool": "place", "arguments": {"target_id": "box"}, "rationale": "red -> box"},
            {"type": "finish", "success": True, "reason": "goal_satisfied", "summary": "both done"},
        ]
    )
    client_ok = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
        transport=lambda *_a: _resp(next(decisions_ok)),
    )
    res_ok = run_open_tool_loop(
        instruction=cmd,
        client=client_ok,
        plugin=plugin_ok,
        limits=OpenToolLimits(max_actions=10, max_pick_attempts=4, timeout_s=30.0),
    )
    assert res_ok.success is True
    assert res_ok.reason == "goal_satisfied"
    assert res_ok.final_verify["goal_satisfied"] is True
    assert res_ok.final_verify["source"] == "multi_verifier"
    assert len(res_ok.final_verify["subtask_verifications"]) == 2

    # Case B: Only first subtask completed -> MUST NOT be green
    plugin_partial = _FakeArucoPlugin()
    decisions_partial = iter(
        [
            {"type": "tool_call", "tool": "calibrate", "arguments": {}, "rationale": "cal"},
            {"type": "tool_call", "tool": "pick", "arguments": {"object_id": "blue"}, "rationale": "pick blue"},
            {"type": "tool_call", "tool": "place_left", "arguments": {}, "rationale": "blue -> left"},
            {"type": "finish", "success": True, "reason": "goal_satisfied", "summary": "claimed done early"},
        ]
    )
    client_partial = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
        transport=lambda *_a: _resp(next(decisions_partial)),
    )
    res_partial = run_open_tool_loop(
        instruction=cmd,
        client=client_partial,
        plugin=plugin_partial,
        limits=OpenToolLimits(max_actions=10, max_pick_attempts=4, timeout_s=30.0),
    )
    assert res_partial.success is False
    assert res_partial.reason == "unverified_finish"
    assert res_partial.final_verify["goal_satisfied"] is False
    assert res_partial.final_verify["source"] == "multi_verifier"


def test_open_tool_loop_enforces_pick_budget() -> None:
    plugin = _FakeArucoPlugin(fail_picks={1, 2, 3})

    def _transport(_url: str, _payload: dict[str, Any], _headers: dict[str, str], _timeout: float) -> dict[str, Any]:
        return _resp({"type": "tool_call", "tool": "pick", "arguments": {"object_id": "red"}, "rationale": "retry"})

    client = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
        transport=_transport,
    )
    result = run_open_tool_loop(
        instruction="Положи красный кубик в зелёную коробку",
        client=client,
        plugin=plugin,
        limits=OpenToolLimits(max_actions=10, max_pick_attempts=2, timeout_s=30.0),
    )

    assert result.success is False
    assert result.reason == "pick_budget_exhausted"
    assert result.pick_attempts == 2


def test_open_tool_loop_reports_redacted_http_401_without_key_leak() -> None:
    plugin = _FakeArucoPlugin()
    secret = "sk-open-tool-super-secret-401"

    def _transport(_url: str, _payload: dict[str, Any], _headers: dict[str, str], _timeout: float) -> dict[str, Any]:
        raise urllib.error.HTTPError(
            url="https://example.test/v1/chat/completions",
            code=401,
            msg="Unauthorized",
            hdrs={},  # type: ignore[arg-type]
            fp=io.BytesIO(f'{{"error":"invalid key {secret}"}}'.encode("utf-8")),
        )

    client = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key=secret, frame_mode="none"),
        transport=_transport,
    )
    events: list[dict[str, Any]] = []
    result = run_open_tool_loop(
        instruction="Положи красный кубик в коробку",
        client=client,
        plugin=plugin,
        limits=OpenToolLimits(max_actions=5, max_pick_attempts=2, timeout_s=30.0),
        on_event=events.append,
    )

    assert result.success is False
    assert result.reason == "vlm_transport_error"
    assert "HTTP 401" in result.final_report.explanation
    assert secret not in json.dumps(events)
    assert secret not in result.final_report.explanation


def _http_json(url: str, *, method: str = "GET", body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _read_sse(url: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with urllib.request.urlopen(url, timeout=15.0) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events


def test_demo_server_aruco_open_tools_mode_and_ui(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MTR_API_KEY", raising=False)
    monkeypatch.delenv("ROUTERAI_API_KEY", raising=False)
    form_secret = "sk-aruco-ui-secret-do-not-leak"

    def _plugin_factory(backend: str, fault_mode: str, seed: int, scenario: str) -> tuple[Any, str, str | None]:
        assert backend == "aruco"
        return _FakeArucoPlugin(), "aruco-test-sha", None

    decisions = iter(
        [
            {"type": "tool_call", "tool": "calibrate", "arguments": {}, "rationale": "cal"},
            {"type": "tool_call", "tool": "pick", "arguments": {"object_id": "red"}, "rationale": "pick"},
            {"type": "tool_call", "tool": "place", "arguments": {"target_id": "box"}, "rationale": "place"},
            {"type": "finish", "success": True, "reason": "goal_satisfied", "summary": "done"},
        ]
    )
    seen_auth: list[str] = []

    def _transport(_url: str, _payload: dict[str, Any], headers: dict[str, str], _timeout: float) -> dict[str, Any]:
        seen_auth.append(headers.get("Authorization", ""))
        return _resp(next(decisions))

    def _patched_client(cfg: VLMConfig, **kw: Any) -> OpenToolVLMClient:
        kw["transport"] = _transport
        return OpenToolVLMClient(cfg, **kw)

    monkeypatch.setattr(demo_server, "OpenToolVLMClient", _patched_client)

    srv = create_server(host="127.0.0.1", port=0, default_backend="aruco", plugin_factory=_plugin_factory)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        with urllib.request.urlopen(f"{base}/", timeout=5.0) as resp:
            html = resp.read().decode("utf-8")
            assert 'value="aruco"' in html
            assert 'value="vlm_open_tools"' in html
            assert "Mock stub" not in html
            assert "frameScrubber" not in html

        code_bad, err_bad = _http_json(
            f"{base}/api/runs",
            method="POST",
            body={
                "instruction": "test",
                "backend": "aruco",
                "planner_mode": "vlm_roles",
                "api_key": form_secret,
            },
        )
        assert code_bad == 400
        assert err_bad["error"] == "invalid_request"

        code, started = _http_json(
            f"{base}/api/runs",
            method="POST",
            body={
                "instruction": "Положи красный кубик в зелёную коробку",
                "backend": "aruco",
                "planner_mode": "vlm_open_tools",
                "playback_speed": 0,
                "frame_mode": "front",
                "api_key": form_secret,
            },
        )
        assert code == 202
        assert form_secret not in json.dumps(started)

        events = _read_sse(f"{base}{started['events_url']}")
        assert form_secret not in json.dumps(events)
        assert seen_auth and all(h == f"Bearer {form_secret}" for h in seen_auth)
        assert any(e.get("event_type") == "tool_catalog" for e in events)
        assert any(e.get("event_type") == "role_decision" and e.get("role") == "open_vlm" for e in events)
        final_ev = [e for e in events if e.get("event_type") == "final"][-1]
        assert final_ev["success"] is True
        assert final_ev["verify"]["goal_satisfied"] is True
        assert final_ev["vlm_stats"]["http_requests"] == 4
    finally:
        srv.shutdown()
        srv.server_close()


def test_demo_server_env_key_bound_to_provider_host_and_health_reports_aruco_sha(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from plugins.aruco_tools import get_aruco_tools_sha

    monkeypatch.delenv("MTR_API_KEY", raising=False)
    monkeypatch.delenv("MTR_BASE_URL", raising=False)
    monkeypatch.setenv("ROUTERAI_API_KEY", "sk-env-routerai-bound-only")
    monkeypatch.setenv("ROUTERAI_BASE_URL", "https://routerai.ru/api/v1")

    srv = create_server(host="127.0.0.1", port=0, default_backend="aruco")
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        code_h, health = _http_json(f"{base}/api/health")
        assert code_h == 200
        assert health["default_backend"] == "aruco"
        assert health["backend_sha"] == get_aruco_tools_sha()
        assert health["backend_sha"] != "234b1404f5febf08d888aa3992957b3b0c68f4e1"

        # Changing vlm_base_url to another host WITHOUT explicit api_key must be rejected (never send .env key to foreign host)
        for mode, backend in (("vlm_open_tools", "aruco"), ("vlm_roles", "oracle"), ("vlm", "oracle")):
            code_bad, err_bad = _http_json(
                f"{base}/api/runs",
                method="POST",
                body={
                    "instruction": "Move red cube to box",
                    "backend": backend,
                    "planner_mode": mode,
                    "vlm_base_url": "https://evil.example/v1",
                },
            )
            assert code_bad == 400
            assert err_bad["error"] == "invalid_request"
            assert "sk-env-routerai-bound-only" not in json.dumps(err_bad)
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.mujoco
def test_aruco_tools_plugin_adapter_real_mujoco_pick_and_place() -> None:
    from plugins.aruco_tools import ArucoToolsPluginAdapter, find_aruco_tools_root

    try:
        find_aruco_tools_root()
    except FileNotFoundError:
        pytest.skip("so101_ArUco-tools sibling repo not installed")

    # Case 1: Model claims finish(success=true) while red cube is still on the table -> MUST NOT be green
    plugin_fake = ArucoToolsPluginAdapter(seed=0)
    try:
        client_fake = OpenToolVLMClient(
            VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
            transport=lambda *_a: _resp({"type": "finish", "success": True, "reason": "goal_satisfied", "summary": "fake"}),
        )
        res_fake = run_open_tool_loop(
            instruction="Положи красный кубик в зелёную коробку",
            client=client_fake,
            plugin=plugin_fake,
            limits=OpenToolLimits(max_actions=6, max_pick_attempts=2, timeout_s=60.0),
        )
        assert res_fake.success is False
        assert res_fake.reason == "unverified_finish"
        assert res_fake.final_verify["goal_satisfied"] is False

        # Negated instruction on real ArUco plugin -> zero motions before any VLM call
        res_neg = run_open_tool_loop(
            instruction="Do not put the red cube in the box",
            client=client_fake,
            plugin=plugin_fake,
            limits=OpenToolLimits(max_actions=6, max_pick_attempts=2, timeout_s=60.0),
        )
        assert res_neg.success is False
        assert res_neg.reason == "negated_instruction"
        assert res_neg.steps_executed == 0
        assert res_neg.final_verify["goal_satisfied"] is False
    finally:
        plugin_fake.close()

    # Case 2: Real calibrate -> pick(red) -> place(box) -> finish(success=true) -> independent verify_placement passes
    plugin = ArucoToolsPluginAdapter(seed=0)
    try:
        tools = {t.name for t in plugin.list_tools()}
        assert {"calibrate", "observe", "locate", "pick", "place", "verify_placement", "move_to", "move_small", "get_frame"} <= tools
        decisions = iter(
            [
                {"type": "tool_call", "tool": "calibrate", "arguments": {}, "rationale": "cal"},
                {"type": "tool_call", "tool": "pick", "arguments": {"object_id": "red"}, "rationale": "pick red"},
                {"type": "tool_call", "tool": "place", "arguments": {"target_id": "box"}, "rationale": "place in box"},
                {"type": "finish", "success": True, "reason": "goal_satisfied", "summary": "done"},
            ]
        )
        client_real = OpenToolVLMClient(
            VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
            transport=lambda *_a: _resp(next(decisions)),
        )
        res_real = run_open_tool_loop(
            instruction="Положи красный кубик в зелёную коробку",
            client=client_real,
            plugin=plugin,
            limits=OpenToolLimits(max_actions=8, max_pick_attempts=3, timeout_s=120.0),
        )
        assert res_real.success is True
        assert res_real.reason == "goal_satisfied"
        assert res_real.final_verify["goal_satisfied"] is True
        assert res_real.final_verify["source"] == "verify_placement"
        assert res_real.final_verify["verified_object"] == "red"
        frame = plugin.invoke_tool("get_frame", {"camera": "front"})
        assert frame.success is True
        assert frame.output["width"] == 1280
        assert frame.output["height"] == 720
    finally:
        plugin.close()

    # Case 3: Real MuJoCo zone transfer (red -> left) + wrong-zone rejection (right) + unstacked verify_stack rejection
    plugin_zone = ArucoToolsPluginAdapter(seed=0)
    try:
        tools_z = {t.name for t in plugin_zone.list_tools()}
        if {"place_left", "verify_zone", "verify_stack"} <= tools_z:
            # Unstacked cubes on table must fail verify_stack
            st_fail = plugin_zone.invoke_tool("verify_stack", {"object_id": "red", "support_id": "blue"})
            assert st_fail.success is False

            # Verify observable gripper release signal transitions False (while holding) -> True (after release)
            plugin_zone.invoke_tool("calibrate", {})
            pick_chk = plugin_zone.invoke_tool("pick", {"object_id": "red"})
            assert pick_chk.success is True
            obs_while_holding = plugin_zone.invoke_tool("observe", {})
            assert obs_while_holding.success is True
            assert obs_while_holding.output["gripper_released"] is False
            assert obs_while_holding.output["held_object_id"] == "held_by_pad_contact"
            assert obs_while_holding.output["gripper_release_signal"] == "simulated_pad_contact+gripper_encoder"

            decisions_z = iter(
                [
                    {"type": "tool_call", "tool": "place_left", "arguments": {}, "rationale": "place left"},
                    {"type": "finish", "success": True, "reason": "goal_satisfied", "summary": "in left"},
                ]
            )
            client_z = OpenToolVLMClient(
                VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
                transport=lambda *_a: _resp(next(decisions_z)),
            )
            res_z = run_open_tool_loop(
                instruction="Положи красный кубик в левую зону (place_left)",
                client=client_z,
                plugin=plugin_zone,
                limits=OpenToolLimits(max_actions=8, max_pick_attempts=3, timeout_s=120.0),
            )
            assert res_z.success is True
            assert res_z.final_verify["goal_satisfied"] is True
            assert res_z.final_verify["source"] == "verify_zone"
            assert res_z.final_verify["verified_zone"] == "left"
            assert res_z.final_observation is not None
            assert res_z.final_observation["gripper_released"] is True
            assert res_z.final_observation["held_object_id"] is None

            # Verify wrong zone ("right") rejects when cube is in "left"
            wrong_z = plugin_zone.invoke_tool("verify_zone", {"object_id": "red", "zone_id": "right"})
            assert wrong_z.success is False
    finally:
        plugin_zone.close()

    # Case 4: Real MuJoCo stack (calibrate -> pick(red) -> stack_cube(blue) -> finish) -> verify_stack passes, wrong support fails
    plugin_stack = ArucoToolsPluginAdapter(seed=0)
    try:
        tools_s = {t.name for t in plugin_stack.list_tools()}
        if {"stack_cube", "verify_stack"} <= tools_s:
            decisions_s = iter(
                [
                    {"type": "tool_call", "tool": "calibrate", "arguments": {}, "rationale": "cal"},
                    {"type": "tool_call", "tool": "pick", "arguments": {"object_id": "red"}, "rationale": "pick red"},
                    {"type": "tool_call", "tool": "stack_cube", "arguments": {"target_object_id": "blue"}, "rationale": "stack red on blue"},
                    {"type": "finish", "success": True, "reason": "goal_satisfied", "summary": "red stacked on blue"},
                ]
            )
            client_s = OpenToolVLMClient(
                VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
                transport=lambda *_a: _resp(next(decisions_s)),
            )
            res_s = run_open_tool_loop(
                instruction="Поставь красный кубик на синий кубик",
                client=client_s,
                plugin=plugin_stack,
                limits=OpenToolLimits(max_actions=8, max_pick_attempts=3, timeout_s=120.0),
            )
            assert res_s.success is True
            assert res_s.reason == "goal_satisfied"
            assert res_s.final_verify["goal_satisfied"] is True
            assert res_s.final_verify["source"] == "verify_stack"
            assert res_s.final_verify["verified_object"] == "red"
            assert res_s.final_verify["verified_support"] == "blue"
            assert res_s.final_observation is not None
            assert res_s.final_observation["gripper_released"] is True
            assert res_s.final_observation["held_object_id"] is None

            # Wrong support ("yellow") must reject on the same stacked scene
            wrong_sup = plugin_stack.invoke_tool("verify_stack", {"object_id": "red", "support_id": "yellow"})
            assert wrong_sup.success is False
    finally:
        plugin_stack.close()
