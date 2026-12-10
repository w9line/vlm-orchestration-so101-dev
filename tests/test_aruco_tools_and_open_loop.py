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
    _parse_decompose_json,
    _verify_open_tool_finish,
    has_negated_instruction,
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


def _dec_subtasks(subtasks: list[dict[str, Any]], reason: str = "decomposed") -> dict[str, Any]:
    return {"status": "ok", "subtasks": subtasks, "reason": reason}


def _dec_box(obj: str = "red", sid: str = "s1") -> dict[str, Any]:
    return _dec_subtasks(
        [{"subtask_id": sid, "kind": "box", "object_id": obj, "destination": "box", "support_id": None, "description": f"{obj} -> box"}],
        reason=f"put {obj} in box",
    )


def _dec_zone(obj: str = "red", zone: str = "left", sid: str = "s1") -> dict[str, Any]:
    return _dec_subtasks(
        [{"subtask_id": sid, "kind": "zone", "object_id": obj, "destination": zone, "support_id": None, "description": f"{obj} -> {zone}"}],
        reason=f"move {obj} to {zone}",
    )


def _dec_stack(obj: str = "red", sup: str = "blue", sid: str = "s1") -> dict[str, Any]:
    return _dec_subtasks(
        [{"subtask_id": sid, "kind": "stack", "object_id": obj, "destination": None, "support_id": sup, "description": f"{obj} on {sup}"}],
        reason=f"stack {obj} on {sup}",
    )


def _tp(steps: list[tuple[str, dict[str, Any], str]], *, subtask_id: str = "s1", reason: str = "planned") -> dict[str, Any]:
    return {
        "status": "ok",
        "subtask_id": subtask_id,
        "steps": [{"tool": t, "arguments": dict(a), "rationale": r} for t, a, r in steps],
        "reason": reason,
    }


def _tp_stop(subtask_id: str = "s1", reason: str = "infeasible") -> dict[str, Any]:
    return {"status": "stop", "subtask_id": subtask_id, "steps": [], "reason": reason}


def _six_role_transport(
    *,
    decompose_replies: list[dict[str, Any]],
    tool_plans: list[dict[str, Any]],
    step_verifies: list[dict[str, Any]] | None = None,
    recoveries: list[dict[str, Any]] | None = None,
    subtask_verifies: list[dict[str, Any]] | None = None,
    mission_verifies: list[dict[str, Any]] | None = None,
    on_call: Any = None,
):
    """Route Chat Completions payloads to scripted per-role responses."""
    it_dec = iter(decompose_replies)
    it_tp = iter(tool_plans)
    it_sv = iter(step_verifies) if step_verifies is not None else None
    it_rec = iter(recoveries) if recoveries is not None else None
    it_s6 = iter(subtask_verifies) if subtask_verifies is not None else None
    it_mv = iter(mission_verifies) if mission_verifies is not None else None

    def _transport(_url: str, payload: dict[str, Any], headers: dict[str, str], _timeout: float) -> dict[str, Any]:
        sys_p = payload["messages"][0]["content"]
        u_raw = payload["messages"][-1]["content"]
        u_txt = u_raw[0]["text"] if isinstance(u_raw, list) else u_raw
        u_obj = json.loads(u_txt)
        model_used = payload.get("model")

        if "Role 1 (decompose)" in sys_p:
            role = "decompose"
            reply = next(it_dec)
        elif "Role 2 (tool_plan)" in sys_p:
            role = "tool_plan"
            reply = dict(next(it_tp))
        elif "Role 3 (step_verify)" in sys_p:
            role = "step_verify"
            if it_sv is not None:
                reply = next(it_sv)
            else:
                ok_step = bool(u_obj["plugin_result"]["success"])
                reply = {
                    "status": "passed" if ok_step else "failed",
                    "reason_code": "step_ok" if ok_step else "step_failed",
                    "evidence": ["plugin telemetry matched" if ok_step else "plugin reported failure"],
                    "state_matches_expected": ok_step,
                }
        elif "Role 4 (recovery)" in sys_p:
            role = "recovery"
            if it_rec is not None:
                reply = next(it_rec)
            else:
                reply = {"action": "replan_subtask", "reason_code": "replan_after_error", "suggested_tool_hint": "pick"}
        elif "Role 6 (subtask_verify)" in sys_p:
            role = "subtask_verify"
            if it_s6 is not None:
                reply = next(it_s6)
            else:
                ok_sub = bool(u_obj["independent_verify"].get("goal_satisfied"))
                reply = {
                    "decision": "complete" if ok_sub else "continue",
                    "reason_code": "verified_ok" if ok_sub else "not_yet",
                    "unmet_condition": None if ok_sub else "goal not verified yet",
                }
        elif "Role 5 (mission_verify)" in sys_p:
            role = "mission_verify"
            if it_mv is not None:
                reply = next(it_mv)
            else:
                ok_m = bool(u_obj["mission_verify_summary"].get("goal_satisfied"))
                reply = {
                    "decision": "complete" if ok_m else "stop",
                    "reason_code": "mission_ok" if ok_m else "mission_incomplete",
                    "summary": "All goals verified" if ok_m else "Mission incomplete",
                }
        else:
            raise AssertionError(f"Unexpected prompt: {sys_p[:80]}")

        if on_call is not None:
            on_call(role, model_used, u_obj, headers)
        return _resp(reply)

    return _transport


def test_open_tool_loop_completes_calibrate_pick_place_with_all_six_roles_and_distinct_models() -> None:
    plugin = _FakeArucoPlugin(fail_picks={1})
    role_calls: list[tuple[str, str]] = []
    role_models = {
        "decompose": "model-1-decompose",
        "tool_plan": "model-2-tool-plan",
        "step_verify": "model-3-step-verify",
        "recovery": "model-4-recovery",
        "subtask_verify": "model-6-subtask-verify",
        "mission_verify": "model-5-mission-verify",
    }

    transport = _six_role_transport(
        decompose_replies=[_dec_box("red")],
        tool_plans=[
            # First plan includes an invalid enum argument to verify schema rejection + Role 2 replanning
            _tp([("calibrate", {}, "cal"), ("pick", {"object_id": "purple"}, "bad enum")]),
            # Replan tries pick(red), which fails on attempt 1 -> Role 3 fails + Role 4 recovery replans
            _tp([("pick", {"object_id": "red"}, "pick red attempt 1")]),
            # Recovery replan succeeds pick(red) -> place(box) -> Role 6 & Role 5 complete
            _tp([("pick", {"object_id": "red"}, "pick red retry"), ("place", {"target_id": "box"}, "place in box")]),
        ],
        on_call=lambda role, model, _u, _h: role_calls.append((role, model)),
    )

    client = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="default-fallback", api_key="sk-test", frame_mode="front"),
        transport=transport,
        role_models=role_models,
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

    # Verify ALL 6 roles ran and each HTTP request used its configured per-role model
    seen_roles = {r for r, _ in role_calls}
    assert seen_roles == {"decompose", "tool_plan", "step_verify", "recovery", "subtask_verify", "mission_verify"}
    for r, m in role_calls:
        assert m == role_models[r]

    step_events = [e for e in events if e.get("event_type") == "step"]
    assert any(e.get("status") == "rejected" for e in step_events)
    assert any(e.get("event_type") == "task_plan_accepted" for e in events)
    assert any(e.get("event_type") == "verify_check" and e["verify"]["goal_satisfied"] is True for e in events)


def test_open_tool_loop_rejects_fake_finish_with_zero_motions() -> None:
    # Claiming complete on Role 6 (subtask_verify) with zero motions -> BLOCKED
    plugin = _FakeArucoPlugin()
    client = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
        transport=_six_role_transport(
            decompose_replies=[_dec_box("red")],
            tool_plans=[_tp([("calibrate", {}, "cal")])],
            subtask_verifies=[{"decision": "complete", "reason_code": "fake_done", "unmet_condition": None}],
        ),
    )
    # Wait: even simpler, test zero-motion tool_plan stop vs Role 6 false complete with 0 actions:
    plugin_zero = _FakeArucoPlugin()
    client_zero = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
        transport=_six_role_transport(
            decompose_replies=[_dec_box("red")],
            tool_plans=[_tp_stop(reason="false_claim")],
        ),
    )
    res_zero = run_open_tool_loop(
        instruction="Положи красный кубик в зелёную коробку",
        client=client_zero,
        plugin=plugin_zero,
        limits=OpenToolLimits(max_actions=10, max_pick_attempts=5, timeout_s=30.0),
    )
    assert res_zero.success is False
    assert res_zero.steps_executed == 0

    # Role 6 claiming complete after non-placement action (cube still on table) -> MUST block with unverified_finish
    events: list[dict[str, Any]] = []
    res = run_open_tool_loop(
        instruction="Положи красный кубик в зелёную коробку",
        client=client,
        plugin=plugin,
        limits=OpenToolLimits(max_actions=10, max_pick_attempts=5, timeout_s=30.0),
        on_event=events.append,
    )
    assert res.success is False
    assert res.reason == "unverified_finish"
    assert res.final_verify["goal_satisfied"] is False
    assert res.final_verify["status"] == "unverified"
    assert res.final_report.status == "stopped"
    assert any(e.get("event_type") == "verify_check" and e["verify"]["goal_satisfied"] is False for e in events)


def test_open_tool_loop_rejects_finish_when_cube_remains_on_table_or_wrong_color() -> None:
    # Case A: calibrate only, cube remains on table, Role 6 false complete -> MUST NOT be green
    plugin_a = _FakeArucoPlugin()
    client_a = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
        transport=_six_role_transport(
            decompose_replies=[_dec_box("red")],
            tool_plans=[_tp([("calibrate", {}, "cal")])],
            subtask_verifies=[{"decision": "complete", "reason_code": "fake_ok", "unmet_condition": None}],
        ),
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

    # Case B: wrong cube ("blue") placed when "red" was requested, Role 6 falsely says complete -> MUST NOT be green
    plugin_b = _FakeArucoPlugin()
    client_b = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
        transport=_six_role_transport(
            decompose_replies=[_dec_box("red")],
            tool_plans=[
                _tp([
                    ("calibrate", {}, "cal"),
                    ("pick", {"object_id": "blue"}, "wrong cube"),
                    ("place", {"target_id": "box"}, "place blue"),
                ])
            ],
            subtask_verifies=[{"decision": "complete", "reason_code": "fake_ok", "unmet_condition": None}],
        ),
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
        goal_override=("red", "box"),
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
        goal_override=("red", "box"),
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
        goal_override=("red", "box"),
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
        goal_override=("red", "box"),
    )
    assert ok_missing_rel is False
    assert reason_missing_rel == "unverified_finish"
    assert info_missing_rel["goal_satisfied"] is False
    assert "gripper_released" in info_missing_rel["detail"]

    # End-to-end loop check: observe fails on the final verification calls -> stays unverified
    class _FailFinalObservePlugin(_FakeArucoPlugin):
        def __init__(self) -> None:
            super().__init__()
            self._obs_calls = 0

        def invoke_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
            if name == "observe":
                self._obs_calls += 1
                if self._obs_calls >= 4:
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
    client = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
        transport=_six_role_transport(
            decompose_replies=[_dec_box("red")],
            tool_plans=[
                _tp([
                    ("calibrate", {}, "cal"),
                    ("pick", {"object_id": "red"}, "pick"),
                    ("place", {"target_id": "box"}, "place"),
                ])
            ],
            subtask_verifies=[{"decision": "complete", "reason_code": "fake_complete", "unmet_condition": None}],
        ),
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
    assert has_negated_instruction("Do not put the red cube in the box") is True
    assert has_negated_instruction("Don't move red cube to box") is True
    assert has_negated_instruction("Не клади красный кубик в зелёную коробку") is True
    assert has_negated_instruction("Не трогай красный кубик") is True
    assert has_negated_instruction("Положи красный кубик в зелёную коробку") is False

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
    # Correct zone: red -> left (arbitrary natural-language phrasing resolved by Role 1 decompose)
    plugin_ok = _FakeArucoPlugin()
    client_ok = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
        transport=_six_role_transport(
            decompose_replies=[_dec_zone("red", "left")],
            tool_plans=[
                _tp([
                    ("calibrate", {}, "cal"),
                    ("pick", {"object_id": "red"}, "pick"),
                    ("place_left", {}, "place left"),
                ])
            ],
        ),
    )
    res_ok = run_open_tool_loop(
        instruction="Пожалуйста перетащи красный кубик куда-нибудь в левую часть стола",
        client=client_ok,
        plugin=plugin_ok,
        limits=OpenToolLimits(max_actions=8, max_pick_attempts=3, timeout_s=30.0),
    )
    assert res_ok.success is True
    assert res_ok.reason == "goal_satisfied"
    assert res_ok.final_verify["goal_satisfied"] is True
    assert res_ok.final_verify["source"] == "verify_zone"
    assert res_ok.final_verify["verified_zone"] == "left"

    # Wrong zone: asked left, model placed in right and Role 6 falsely claims complete -> MUST NOT be green
    plugin_wrong = _FakeArucoPlugin()
    client_wrong = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
        transport=_six_role_transport(
            decompose_replies=[_dec_zone("red", "left")],
            tool_plans=[
                _tp([
                    ("calibrate", {}, "cal"),
                    ("pick", {"object_id": "red"}, "pick"),
                    ("place_right", {}, "wrong zone"),
                ])
            ],
            subtask_verifies=[{"decision": "complete", "reason_code": "fake_zone_ok", "unmet_condition": None}],
        ),
    )
    res_wrong = run_open_tool_loop(
        instruction="Положи красный кубик в левую зону",
        client=client_wrong,
        plugin=plugin_wrong,
        limits=OpenToolLimits(max_actions=8, max_pick_attempts=3, timeout_s=30.0),
    )
    assert res_wrong.success is False
    assert res_wrong.reason == "unverified_finish"
    assert res_wrong.final_verify["goal_satisfied"] is False
    assert res_wrong.final_verify["source"] == "verify_zone"


def test_open_tool_loop_verifies_stack_and_rejects_wrong_support() -> None:
    # Correct stack: red on blue
    plugin_ok = _FakeArucoPlugin()
    client_ok = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
        transport=_six_role_transport(
            decompose_replies=[_dec_stack("red", "blue")],
            tool_plans=[
                _tp([
                    ("calibrate", {}, "cal"),
                    ("pick", {"object_id": "red"}, "pick"),
                    ("place", {"target_id": "blue"}, "stack on blue"),
                ])
            ],
        ),
    )
    res_ok = run_open_tool_loop(
        instruction="Сделай башенку: красный куб поставь сверху синего",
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

    # Wrong support: asked red on blue, model placed red on yellow, Role 6 claims complete -> MUST NOT be green
    plugin_wrong = _FakeArucoPlugin()
    client_wrong = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
        transport=_six_role_transport(
            decompose_replies=[_dec_stack("red", "blue")],
            tool_plans=[
                _tp([
                    ("calibrate", {}, "cal"),
                    ("pick", {"object_id": "red"}, "pick"),
                    ("place", {"target_id": "yellow"}, "wrong support"),
                ])
            ],
            subtask_verifies=[{"decision": "complete", "reason_code": "fake_stack_ok", "unmet_condition": None}],
        ),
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


def test_open_tool_loop_task_decompose_regressions_and_strict_schema() -> None:
    # Strict JSON validator rejects non-empty subtasks when status != 'ok', missing/extra keys, or invalid destination
    with pytest.raises(ValueError):
        _parse_decompose_json({"status": "negated", "subtasks": [{"subtask_id": "s1"}], "reason": "bad"})
    with pytest.raises(ValueError):
        _parse_decompose_json({"status": "ok", "subtasks": [], "reason": "empty"})
    with pytest.raises(ValueError):
        _parse_decompose_json(
            {
                "status": "ok",
                "subtasks": [
                    {"subtask_id": "s1", "kind": "box", "object_id": "red", "destination": "left", "support_id": None, "description": "bad"}
                ],
                "reason": "contradictory",
            }
        )
    with pytest.raises(ValueError):
        _parse_decompose_json({"status": "ok", "subtasks": [], "reason": "ok", "extra": 1})

    # Regression 1: Prohibition ("Запрещаю перемещать жёлтый кубик вправо") stops before VLM or motion
    plugin_forbid = _FakeArucoPlugin()
    called_forbid = False

    def _forbid_transport(*_a: Any) -> dict[str, Any]:
        nonlocal called_forbid
        called_forbid = True
        return _resp(_dec_zone("yellow", "right"))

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

    # Regression 2: Malformed task_decompose JSON stops before any motion with reason="invalid_goal_parse"
    plugin_err = _FakeArucoPlugin()
    events_err: list[dict[str, Any]] = []
    client_err = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
        transport=lambda *_a: _resp({"status": "ok", "subtasks": [{"subtask_id": "s1", "kind": "box", "object_id": [], "destination": "box", "support_id": None, "description": "bad"}], "reason": "bad"}),
    )
    res_err = run_open_tool_loop(
        instruction="Leave every cube alone",
        client=client_err,
        plugin=plugin_err,
        limits=OpenToolLimits(max_actions=8, max_pick_attempts=3, timeout_s=30.0, max_format_repairs=0),
        on_event=events_err.append,
    )
    assert res_err.success is False
    assert res_err.reason == "invalid_goal_parse"
    assert res_err.steps_executed == 0
    assert plugin_err.motion_calls == []
    assert any(
        e.get("event_type") == "role_decision"
        and e.get("role") == "decompose"
        and e.get("status") == "failed"
        and e.get("reason") == "invalid_goal_parse"
        for e in events_err
    )

    # Regression 3: Implicit negation / ambiguous / unsupported from task_decompose all stop with 0 motions
    for cmd, decompose_reply, expected_reason in (
        (
            "Оставь жёлтый кубик в покое, даже если он справа",
            {"status": "negated", "subtasks": [], "reason": "leave alone"},
            "negated_instruction",
        ),
        (
            "Положи кубик справа рядом с жёлтым кубиком",
            {"status": "ambiguous", "subtasks": [], "reason": "object color not specified"},
            "goal_confirmation_required",
        ),
        (
            "Leave every cube alone",
            {"status": "negated", "subtasks": [], "reason": "leave every cube alone"},
            "negated_instruction",
        ),
        (
            "Подними руку и помаши камере",
            {"status": "unsupported", "subtasks": [], "reason": "free-form gesture"},
            "goal_confirmation_required",
        ),
    ):
        plugin = _FakeArucoPlugin()
        replies = iter(
            [
                decompose_reply,
                {"type": "tool_call", "tool": "calibrate", "arguments": {}, "rationale": "should never run"},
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
    cmd = "перенеси синий куб влево а потом красный куб в зеленый контейнер и зеленый куб вправо"
    multi_decompose = _dec_subtasks(
        [
            {"subtask_id": "s1", "kind": "zone", "object_id": "blue", "destination": "left", "support_id": None, "description": "синий -> влево"},
            {"subtask_id": "s2", "kind": "box", "object_id": "red", "destination": "box", "support_id": None, "description": "красный -> коробка"},
            {"subtask_id": "s3", "kind": "zone", "object_id": "green", "destination": "right", "support_id": None, "description": "зелёный -> вправо"},
        ],
        reason="three sequential transfers",
    )

    # Case A: All 3 subtasks completed step-by-step via 6 roles -> active_subtask advances & multi_verifier confirms all 3
    plugin_ok = _FakeArucoPlugin()
    seen_active_subtasks: list[str] = []
    seen_roles: set[str] = set()

    def _on_call_multi(role: str, _model: str, u_obj: dict[str, Any], _hdrs: dict[str, str]) -> None:
        seen_roles.add(role)
        if role == "tool_plan" and "active_subtask" in u_obj:
            seen_active_subtasks.append(u_obj["active_subtask"]["subtask_id"])

    client_ok = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
        transport=_six_role_transport(
            decompose_replies=[multi_decompose],
            tool_plans=[
                _tp([("calibrate", {}, "cal"), ("pick", {"object_id": "blue"}, "pick blue"), ("place_left", {}, "blue -> left")], subtask_id="s1"),
                _tp([("pick", {"object_id": "red"}, "pick red"), ("place", {"target_id": "box"}, "red -> box")], subtask_id="s2"),
                _tp([("pick", {"object_id": "green"}, "pick green"), ("place_right", {}, "green -> right")], subtask_id="s3"),
            ],
            on_call=_on_call_multi,
        ),
    )
    events_ok: list[dict[str, Any]] = []
    res_ok = run_open_tool_loop(
        instruction=cmd,
        client=client_ok,
        plugin=plugin_ok,
        limits=OpenToolLimits(max_actions=12, max_pick_attempts=6, timeout_s=30.0),
        on_event=events_ok.append,
    )
    assert res_ok.success is True
    assert res_ok.reason == "goal_satisfied"
    assert res_ok.final_verify["goal_satisfied"] is True
    assert res_ok.final_verify["source"] == "multi_verifier"
    assert len(res_ok.final_verify["subtask_verifications"]) == 3
    assert seen_active_subtasks == ["s1", "s2", "s3"]
    assert {"decompose", "tool_plan", "step_verify", "subtask_verify", "mission_verify"} <= seen_roles
    assert any(e.get("event_type") == "plan_created" for e in events_ok)
    assert any(e.get("event_type") == "plan_updated" and e["plan"]["status"] == "completed" for e in events_ok)

    # Case B: Only s1 completed, Role 6 falsely says complete on s2 -> MUST NOT be green
    plugin_partial = _FakeArucoPlugin()
    client_partial = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
        transport=_six_role_transport(
            decompose_replies=[multi_decompose],
            tool_plans=[
                _tp([("calibrate", {}, "cal"), ("pick", {"object_id": "blue"}, "pick blue"), ("place_left", {}, "blue -> left")], subtask_id="s1"),
                _tp([("pick", {"object_id": "red"}, "pick red")], subtask_id="s2"),
            ],
            subtask_verifies=[
                {"decision": "complete", "reason_code": "s1_ok", "unmet_condition": None},
                {"decision": "complete", "reason_code": "claimed_done_early", "unmet_condition": None},
            ],
        ),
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


def test_open_tool_loop_enforces_pick_budget() -> None:
    plugin = _FakeArucoPlugin(fail_picks={1, 2, 3})

    client = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
        transport=_six_role_transport(
            decompose_replies=[_dec_box("red")],
            tool_plans=[
                _tp([("pick", {"object_id": "red"}, "try 1")]),
                _tp([("pick", {"object_id": "red"}, "try 2")]),
            ],
        ),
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

    seen_auth: list[str] = []
    seen_role_models: dict[str, str] = {}

    def _on_srv_call(role: str, model_used: str, _u: dict[str, Any], headers: dict[str, str]) -> None:
        seen_auth.append(headers.get("Authorization", ""))
        seen_role_models[role] = model_used

    transport_srv = _six_role_transport(
        decompose_replies=[_dec_box("red")],
        tool_plans=[
            _tp([
                ("calibrate", {}, "cal"),
                ("pick", {"object_id": "red"}, "pick"),
                ("place", {"target_id": "box"}, "place"),
            ])
        ],
        on_call=_on_srv_call,
    )

    def _patched_client(cfg: VLMConfig, **kw: Any) -> OpenToolVLMClient:
        kw["transport"] = transport_srv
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
            assert "roleModelDecompose" in html
            assert "roleModelMissionVerify" in html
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

        code_bad_rm, _ = _http_json(
            f"{base}/api/runs",
            method="POST",
            body={
                "instruction": "test",
                "backend": "aruco",
                "planner_mode": "vlm_open_tools",
                "role_models": {"unknown_role": "foo"},
                "api_key": form_secret,
            },
        )
        assert code_bad_rm == 400

        code, started = _http_json(
            f"{base}/api/runs",
            method="POST",
            body={
                "instruction": "Положи красный кубик в зелёную коробку",
                "backend": "aruco",
                "planner_mode": "vlm_open_tools",
                "playback_speed": 0,
                "frame_mode": "front",
                "role_models": {
                    "decompose": "m-dec",
                    "tool_plan": "m-tp",
                    "step_verify": "m-sv",
                    "subtask_verify": "m-s6",
                    "mission_verify": "m-mv",
                },
                "api_key": form_secret,
            },
        )
        assert code == 202
        assert form_secret not in json.dumps(started)

        events = _read_sse(f"{base}{started['events_url']}")
        assert form_secret not in json.dumps(events)
        assert seen_auth and all(h == f"Bearer {form_secret}" for h in seen_auth)
        assert any(e.get("event_type") == "tool_catalog" for e in events)
        roles_emitted = {e.get("role") for e in events if e.get("event_type") == "role_decision"}
        assert {"decompose", "tool_plan", "step_verify", "subtask_verify", "mission_verify"} <= roles_emitted
        assert seen_role_models["decompose"] == "m-dec"
        assert seen_role_models["tool_plan"] == "m-tp"
        assert seen_role_models["step_verify"] == "m-sv"
        assert seen_role_models["subtask_verify"] == "m-s6"
        assert seen_role_models["mission_verify"] == "m-mv"
        final_ev = [e for e in events if e.get("event_type") == "final"][-1]
        assert final_ev["success"] is True
        assert final_ev["verify"]["goal_satisfied"] is True
        assert final_ev["vlm_stats"]["http_requests"] == 7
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

    # Case 1: Model claims complete while red cube is still on the table -> MUST NOT be green
    plugin_fake = ArucoToolsPluginAdapter(seed=0)
    try:
        client_fake = OpenToolVLMClient(
            VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
            transport=_six_role_transport(
                decompose_replies=[_dec_box("red")],
                tool_plans=[_tp([("calibrate", {}, "cal")])],
                subtask_verifies=[{"decision": "complete", "reason_code": "fake_complete", "unmet_condition": None}],
            ),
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
        client_real = OpenToolVLMClient(
            VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
            transport=_six_role_transport(
                decompose_replies=[_dec_box("red")],
                tool_plans=[
                    _tp([
                        ("calibrate", {}, "cal"),
                        ("pick", {"object_id": "red"}, "pick red"),
                        ("place", {"target_id": "box"}, "place in box"),
                    ])
                ],
            ),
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

            client_z = OpenToolVLMClient(
                VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
                transport=_six_role_transport(
                    decompose_replies=[_dec_zone("red", "left")],
                    tool_plans=[_tp([("place_left", {}, "place left")])],
                ),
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
            client_s = OpenToolVLMClient(
                VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
                transport=_six_role_transport(
                    decompose_replies=[_dec_stack("red", "blue")],
                    tool_plans=[
                        _tp([
                            ("calibrate", {}, "cal"),
                            ("pick", {"object_id": "red"}, "pick red"),
                            ("stack_cube", {"target_object_id": "blue"}, "stack red on blue"),
                        ])
                    ],
                ),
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


def test_open_tool_loop_subtask_already_completed_gates_on_independent_verify() -> None:
    """Role 2 stop('subtask_already_completed') must pass only if physical verify succeeds, else replan cleanly."""
    # Case A: 0-action claim cannot bypass independent 0-action guard even if physical verify passes
    plugin_zero = _FakeArucoPlugin()
    try:
        plugin_zero.calibrated = True
        plugin_zero.placed_in_box = True
        plugin_zero.last_placed_object = "red"
        client_zero = OpenToolVLMClient(
            VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
            transport=_six_role_transport(
                decompose_replies=[_dec_box("red")],
                tool_plans=[_tp_stop("s1", reason="subtask_already_completed")],
                mission_verifies=[{"decision": "complete", "reason_code": "all_ok", "summary": "verified"}],
            ),
        )
        res_zero = run_open_tool_loop(
            instruction="Положи красный кубик в зелёную коробку",
            client=client_zero,
            plugin=plugin_zero,
            limits=OpenToolLimits(max_actions=6, max_pick_attempts=2, max_tool_replans_per_subtask=0, timeout_s=30.0),
        )
        assert res_zero.success is False
        assert res_zero.reason == "unverified_finish"
    finally:
        plugin_zero.close()

    # Case B: Role 2 falsely claims subtask_already_completed for s2 before blue->left; controller checks physical verify (fails), replans, and completes!
    plugin_replan = _FakeArucoPlugin()
    try:
        plugin_replan.calibrated = True
        client_rep = OpenToolVLMClient(
            VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
            transport=_six_role_transport(
                decompose_replies=[
                    _dec_subtasks(
                        [
                            {"subtask_id": "s1", "kind": "box", "object_id": "red", "destination": "box", "support_id": None, "description": "red->box"},
                            {"subtask_id": "s2", "kind": "zone", "object_id": "blue", "destination": "left", "support_id": None, "description": "blue->left"},
                        ],
                        reason="ok",
                    )
                ],
                tool_plans=[
                    _tp([("pick", {"object_id": "red"}, "p"), ("place", {"target_id": "box"}, "pl")], subtask_id="s1"),
                    _tp_stop("s2", reason="subtask_already_completed"),
                    _tp([("pick", {"object_id": "blue"}, "p"), ("place_left", {}, "pl")], subtask_id="s2"),
                ],
            ),
        )
        res_rep = run_open_tool_loop(
            instruction="Положи красный кубик в коробку и синий влево",
            client=client_rep,
            plugin=plugin_replan,
            limits=OpenToolLimits(max_actions=10, max_pick_attempts=4, timeout_s=30.0),
        )
        assert res_rep.success is True
        assert res_rep.reason == "goal_satisfied"
    finally:
        plugin_replan.close()

    # Case C: Role 6 asks continue on s1 even after red->box physically succeeded; Role 2 then returns stop('subtask_already_completed') and independent verify passes s1
    plugin_verified = _FakeArucoPlugin()
    try:
        plugin_verified.calibrated = True
        client_ver = OpenToolVLMClient(
            VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
            transport=_six_role_transport(
                decompose_replies=[_dec_box("red")],
                tool_plans=[
                    _tp([("pick", {"object_id": "red"}, "p"), ("place", {"target_id": "box"}, "pl")], subtask_id="s1"),
                    _tp_stop("s1", reason="subtask_already_completed"),
                ],
                subtask_verifies=[
                    {"decision": "continue", "reason_code": "recheck", "unmet_condition": "recheck box"},
                ],
                mission_verifies=[
                    {"decision": "complete", "reason_code": "all_ok", "summary": "done"},
                ],
            ),
        )
        res_ver = run_open_tool_loop(
            instruction="Положи красный кубик в коробку",
            client=client_ver,
            plugin=plugin_verified,
            limits=OpenToolLimits(max_actions=10, max_pick_attempts=4, timeout_s=30.0),
        )
        assert res_ver.success is True
        assert res_ver.reason == "goal_satisfied"
    finally:
        plugin_verified.close()


@pytest.mark.mujoco
def test_aruco_box_detection_seeds_5_6_and_front_stack_occlusion() -> None:
    """Box detector must handle edge-shifted seeds 5 & 6, and verify_stack must handle front occlusion."""
    from plugins.aruco_tools import ArucoToolsPluginAdapter, find_aruco_tools_root

    try:
        find_aruco_tools_root()
    except FileNotFoundError:
        pytest.skip("so101_ArUco-tools sibling repo not installed")

    for sd in (5, 6):
        p = ArucoToolsPluginAdapter(seed=sd)
        try:
            obs = p._plugin.observe()
            box = next((o for o in obs.objects if o["id"] == "box"), None)
            assert box is not None, f"box missing on seed={sd}"
            assert float(box.get("bbox_fit_residual_px", 99.0)) < 12.0
        finally:
            p.close()

    ps = ArucoToolsPluginAdapter(seed=1)
    try:
        assert ps.invoke_tool("calibrate", {}).success is True
        assert ps.invoke_tool("pick", {"object_id": "red"}).success is True
        st = ps.invoke_tool("stack_cube", {"target_object_id": "green"})
        assert st.success is True
        vs = ps.invoke_tool("verify_stack", {"object_id": "red", "support_id": "green"})
        assert vs.success is True
        wrong = ps.invoke_tool("verify_stack", {"object_id": "red", "support_id": "blue"})
        assert wrong.success is False
    finally:
        ps.close()
