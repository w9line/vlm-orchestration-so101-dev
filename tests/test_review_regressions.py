"""Regression tests covering all Codex review P1/P2 findings and gripper semantics."""
from __future__ import annotations

import json
import time
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from orchestrator.cli import build_transfer_goal
from orchestrator.contracts import Decision, ErrorInfo, RunLimits, StepContext, ToolResult
from orchestrator.loop import run
from orchestrator.planners.deterministic import DeterministicPlanner
from orchestrator.planners.vlm import VLMConfig, VLMPlanner
from plugins.mock import MockOraclePlugin


class _ScriptedPlanner:
    mode = "deterministic"

    def __init__(self, decisions: list[Decision], delay_s: float = 0.0) -> None:
        self._decisions = iter(decisions)
        self._delay_s = delay_s

    def choose(self, context: StepContext) -> Decision:
        if self._delay_s > 0:
            time.sleep(self._delay_s)
        return next(self._decisions)


def test_p1_valid_schema_wrong_target_blocked_before_dispatch() -> None:
    plugin = MockOraclePlugin(seed=0)
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")
    # Valid schema, existing object in scene, but NOT the goal target!
    planner = _ScriptedPlanner([Decision.tool_call("pick", {"target": "green_cube_01"})])

    result = run(goal, planner, plugin, limits=RunLimits(max_actions=4, max_pick_attempts=2))

    assert result.success is False
    assert result.reason == "invalid_state_precondition"
    assert result.steps_executed == 0
    assert plugin.motion_calls == []


def test_p1_wrong_destination_and_pick_while_holding_blocked_before_dispatch() -> None:
    plugin = MockOraclePlugin(seed=0)
    plugin._held_object_id = "red_cube_01"
    plugin._gripper = "holding"
    plugin._objects["red_cube_01"]["held"] = True
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")

    # Pick while already holding -> blocked before dispatch
    res_pick = run(goal, _ScriptedPlanner([Decision.tool_call("pick", {"target": "red_cube_01"})]), plugin)
    assert res_pick.success is False
    assert res_pick.reason == "invalid_state_precondition"
    assert plugin.motion_calls == []

    # Place to wrong region -> blocked before dispatch
    res_place = run(
        goal,
        _ScriptedPlanner([Decision.tool_call("place", {"destination": {"kind": "region", "region": "right"}})]),
        plugin,
    )
    assert res_place.success is False
    assert res_place.reason == "invalid_state_precondition"
    assert plugin.motion_calls == []


def test_p1_structured_verify_failure_stops_motion() -> None:
    class _FailingVerifyPlugin(MockOraclePlugin):
        def invoke_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
            if name == "verify":
                return ToolResult(
                    action_id="ver-fail-1",
                    tool="verify",
                    success=False,
                    status="failed",
                    duration_ms=1.0,
                    error=ErrorInfo(code="INVALID_ARGUMENT", message="bad predicate", retryable=False),
                )
            return super().invoke_tool(name, arguments)

    plugin = _FailingVerifyPlugin()
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")

    result = run(goal, DeterministicPlanner(), plugin)

    assert result.success is False
    assert result.reason == "verify_failed"
    assert plugin.motion_calls == []


def test_p1_non_retryable_action_error_stops_immediately() -> None:
    class _NonRetryablePickPlugin(MockOraclePlugin):
        def invoke_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
            if name == "pick":
                self.motion_calls.append((name, arguments))
                return ToolResult(
                    action_id="pick-fatal-1",
                    tool="pick",
                    success=False,
                    status="failed",
                    duration_ms=1.0,
                    error=ErrorInfo(code="TARGET_UNREACHABLE", message="out of workspace", retryable=False),
                )
            return super().invoke_tool(name, arguments)

    plugin = _NonRetryablePickPlugin()
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")

    result = run(goal, DeterministicPlanner(), plugin, limits=RunLimits(max_actions=6, max_pick_attempts=2))

    assert result.success is False
    assert result.reason == "non_retryable_action_error"
    assert result.steps_executed == 1
    assert len(plugin.motion_calls) == 1


def test_p1_action_exception_runs_observe_and_verify_before_deciding() -> None:
    class _PostCompleteCrashPlugin(MockOraclePlugin):
        def invoke_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
            if name == "place":
                # Physically completes the place, then raises transport exception
                super().invoke_tool(name, arguments)
                raise RuntimeError("socket dropped after physical release")
            return super().invoke_tool(name, arguments)

    plugin = _PostCompleteCrashPlugin()
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")

    result = run(goal, DeterministicPlanner(), plugin, limits=RunLimits(max_actions=6, max_pick_attempts=2))

    assert result.success is True
    assert result.reason == "goal_satisfied"
    assert result.steps_executed == 2


def test_p1_deadline_exceeded_after_planner_response_blocks_dispatch() -> None:
    plugin = MockOraclePlugin(seed=0)
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")
    planner = _ScriptedPlanner([Decision.tool_call("pick", {"target": "red_cube_01"})], delay_s=0.08)

    result = run(goal, planner, plugin, limits=RunLimits(max_actions=6, max_pick_attempts=2, timeout_s=0.03))

    assert result.success is False
    assert result.reason == "timeout_exceeded"
    assert result.steps_executed == 0
    assert plugin.motion_calls == []


def test_p1_trace_allowlist_redacts_secrets_and_images_from_errors_and_rejected_decisions(tmp_path: Path) -> None:
    secret_str = "FAKE_SECRET_MARKER_987654321"
    img_str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="

    class _LeakyErrorPlugin(MockOraclePlugin):
        def invoke_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
            if name == "pick":
                self.motion_calls.append((name, arguments))
                return ToolResult(
                    action_id="pick-leak-1",
                    tool="pick",
                    success=False,
                    status="failed",
                    duration_ms=1.0,
                    error=ErrorInfo(
                        code="GRASP_FAILED",
                        message=f"leaked {secret_str} and {img_str}",
                        retryable=False,
                        details={"raw_dump": secret_str, "frame": img_str},
                    ),
                )
            return super().invoke_tool(name, arguments)

    # Case 1: secret + image in plugin error message/details
    trace1 = tmp_path / "trace_plugin_err.jsonl"
    run(
        build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left"),
        DeterministicPlanner(),
        _LeakyErrorPlugin(),
        trace_path=trace1,
    )
    text1 = trace1.read_text(encoding="utf-8")
    assert secret_str not in text1
    assert img_str not in text1

    # Case 2: secret + image in rejected planner decision arguments
    trace2 = tmp_path / "trace_rejected.jsonl"
    bad_planner = _ScriptedPlanner(
        [Decision.tool_call("pick", {"target": "red_cube_01", "secret": secret_str, "img": img_str})]
    )
    run(
        build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left"),
        bad_planner,
        MockOraclePlugin(),
        trace_path=trace2,
    )
    text2 = trace2.read_text(encoding="utf-8")
    assert secret_str not in text2
    assert img_str not in text2


def test_p2_strict_decision_from_dict_rejects_extra_keys_and_non_dict_args() -> None:
    with pytest.raises(ValueError):
        Decision.from_dict({"type": "tool_call", "tool": "pick", "arguments": {"target": "red_cube_01"}, "extra": 1})
    with pytest.raises(ValueError):
        Decision.from_dict({"type": "tool_call", "tool": "pick", "arguments": [["target", "red_cube_01"]]})
    with pytest.raises(ValueError):
        Decision.from_dict({"type": "stop", "reason": "Free form sentence with spaces!"})
    with pytest.raises(ValueError):
        Decision.from_dict({"type": "stop", "reason": 123})


def test_p2_vlm_transport_and_frame_unavailable_are_explicit_reasons() -> None:
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")

    # Missing frame in front mode -> explicit frame_unavailable (no silent text fallback)
    cfg_front = VLMConfig(base_url="https://mtr.example/v1", model="deepseek-v4.1-flash", frame_mode="front")
    planner_no_frame = VLMPlanner(cfg_front, frame_provider=lambda cam: None)
    res_frame = run(goal, planner_no_frame, MockOraclePlugin())
    assert res_frame.success is False
    assert res_frame.reason == "frame_unavailable"

    # Transport error -> explicit vlm_transport_error (not format repair)
    def _failing_transport(url: str, payload: dict[str, Any], headers: dict[str, str], timeout_s: float) -> dict[str, Any]:
        raise urllib.error.URLError("connection timed out")

    cfg_text = VLMConfig(base_url="https://mtr.example/v1", model="deepseek-v4.1-flash", frame_mode="none")
    planner_net_err = VLMPlanner(cfg_text, transport=_failing_transport)
    res_net = run(goal, planner_net_err, MockOraclePlugin())
    assert res_net.success is False
    assert res_net.reason == "vlm_transport_error"


def test_gripper_unknown_on_start_is_not_confirmed_release_and_missing_fields_block_motion() -> None:
    # Startup unknown gripper: initial_check has gripper_released=False, but first pick still succeeds.
    plugin = MockOraclePlugin(seed=0)
    plugin._gripper = "unknown"
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")

    result = run(goal, DeterministicPlanner(), plugin)
    assert result.success is True
    initial_check = next(ev for ev in result.events if ev["event_type"] == "initial_check")
    assert initial_check["verify"]["gripper_released"] is False
    assert result.final_verify is not None
    assert result.final_verify["gripper_released"] is True

    # Missing gripper/held_object_id fields in observation -> block motion!
    class _MissingFieldsPlugin(MockOraclePlugin):
        def _snapshot(self) -> dict[str, Any]:
            snap = super()._snapshot()
            snap.pop("gripper")
            snap.pop("held_object_id")
            return snap

    res_missing = run(goal, _ScriptedPlanner([Decision.tool_call("pick", {"target": "red_cube_01"})]), _MissingFieldsPlugin())
    assert res_missing.success is False
    assert res_missing.reason == "invalid_state_precondition"


def test_p2_negated_instruction_is_rejected_without_motion() -> None:
    from orchestrator.goal_resolver import resolve_goal_from_observation

    obs = {
        "gripper": "open",
        "held_object_id": None,
        "objects": [{"id": "red_cube_01", "color": "red", "kind": "cube", "region": "right"}],
    }
    for phrase in ("Don't move the red cube left", "Do not move red_cube_01 to left", "Не трогай красный кубик влево"):
        res = resolve_goal_from_observation(phrase, obs)
        assert res.goal is None
        assert res.reason == "unsupported_goal"


def test_p2_release_target_object_forbidden_and_nan_timeout_rejected() -> None:
    with pytest.raises(ValueError):
        RunLimits(timeout_s=float("nan"))

    plugin = MockOraclePlugin(seed=0, enable_release=True)
    plugin._held_object_id = "red_cube_01"
    plugin._gripper = "holding"
    plugin._objects["red_cube_01"]["held"] = True
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")

    # Hallucinated release when holding the GOAL target itself must be blocked!
    result = run(goal, _ScriptedPlanner([Decision.tool_call("release", {})]), plugin)
    assert result.success is False
    assert result.reason == "invalid_state_precondition"
    assert plugin.motion_calls == []


def test_p2_vlm_request_timeout_clamped_to_remaining_budget_and_trace_sanitizes_raw_error_code(tmp_path: Path) -> None:
    seen_timeouts: list[float] = []

    def _spy_transport(url: str, payload: dict[str, Any], headers: dict[str, str], timeout_s: float) -> dict[str, Any]:
        seen_timeouts.append(timeout_s)
        return {"choices": [{"message": {"content": '{"type":"tool_call","tool":"pick","arguments":{"target":"red_cube_01"}}'}}]}

    class _MaliciousCodePlugin(MockOraclePlugin):
        def invoke_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
            if name == "pick":
                self.motion_calls.append((name, arguments))
                return ToolResult(
                    action_id="bad-1",
                    tool="pick",
                    success=False,
                    status="failed",
                    duration_ms=1.0,
                    error=ErrorInfo(
                        code="RAW_SECRET sk-leak-marker data:image/png;base64,AAA",
                        message="raw msg",
                        retryable=False,
                    ),
                )
            return super().invoke_tool(name, arguments)

    cfg = VLMConfig(base_url="https://routerai.ru/api/v1", model="google/gemini-3.1-flash-lite", timeout_s=60.0)
    planner = VLMPlanner(cfg, transport=_spy_transport)
    trace_file = tmp_path / "sanitized_code.jsonl"

    result = run(
        build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left"),
        planner,
        _MaliciousCodePlugin(),
        limits=RunLimits(max_actions=6, max_pick_attempts=2, timeout_s=5.0),
        trace_path=trace_file,
    )

    assert result.success is False
    assert seen_timeouts and seen_timeouts[0] <= 5.0
    trace_text = trace_file.read_text(encoding="utf-8")
    assert "sk-leak-marker" not in trace_text
    assert "data:image/png;base64" not in trace_text


def test_audit_nominal_transfer_advances_plan_without_spurious_replan_and_preserves_steps_taken(tmp_path: Path) -> None:
    plugin = MockOraclePlugin(seed=0, initial_region="right")
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")
    trace_file = tmp_path / "nominal.jsonl"

    result = run(goal, DeterministicPlanner(), plugin, trace_path=trace_file)

    assert result.success is True
    assert result.plan is not None
    assert result.plan.version == 1
    assert not any(ev["event_type"] == "plan_updated" for ev in result.events)
    assert result.final_report is not None
    assert result.final_report.steps_taken == ("1:pick(completed)", "2:place(completed)")
    assert result.final_report.recovery_events == ()


def test_audit_single_grasp_failure_replans_exactly_once_and_preserves_report() -> None:
    from plugins.oracle import SyntheticFirstGraspFaultPlugin

    plugin = SyntheticFirstGraspFaultPlugin(MockOraclePlugin(seed=0), fail_pick_call_number=1)
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")

    result = run(goal, DeterministicPlanner(), plugin, fault_source="injected_adapter_fault")

    assert result.success is True
    plan_updates = [ev for ev in result.events if ev["event_type"] == "plan_updated"]
    assert len(plan_updates) == 1
    assert result.plan is not None
    assert result.plan.version == 2
    assert result.final_report is not None
    assert result.final_report.steps_taken == ("1:pick(failed)", "2:pick(completed)", "3:place(completed)")
    assert result.final_report.recovery_events == ("step1:GRASP_FAILED->re_observe_and_retry_pick",)


def test_audit_goal_resolver_word_boundaries_negations_and_conflicting_color() -> None:
    from orchestrator.goal_resolver import resolve_goal_from_observation

    obs = {
        "gripper": "open",
        "held_object_id": None,
        "objects": [
            {"id": "red_cube_01", "color": "red", "kind": "cube", "region": "right"},
            {"id": "blue_cube_01", "color": "blue", "kind": "cube", "region": "center"},
        ],
    }
    # Substring false positives must NOT match 'right' or 'blue'
    assert resolve_goal_from_observation("Исправь красный кубик", obs).reason == "ambiguous_goal"
    assert resolve_goal_from_observation("Синхронизируй сцену влево", obs).reason == "ambiguous_goal"
    # Explicit ID + conflicting second color -> ambiguous_goal
    assert resolve_goal_from_observation("Move red_cube_01 and blue cube to left", obs).reason == "ambiguous_goal"
    # Russian negation -> unsupported_goal
    assert resolve_goal_from_observation("Не надо двигать красный кубик влево", obs).reason == "unsupported_goal"


def test_audit_cli_rejected_goal_writes_trace_when_trace_out_provided(tmp_path: Path, capsys) -> None:
    from orchestrator.cli import main as cli_main

    trace_file = tmp_path / "rejected_cli.jsonl"
    code = cli_main(["--instruction", "Move something somewhere", "--backend", "mock", "--trace-out", str(trace_file)])
    payload = json.loads(capsys.readouterr().out)

    assert code == 2
    assert payload["reason"] == "ambiguous_goal"
    assert trace_file.exists()
    logged = json.loads(trace_file.read_text(encoding="utf-8").strip())
    assert logged["event_type"] == "final"
    assert logged["reason"] == "ambiguous_goal"
    assert logged["steps_executed"] == 0


def test_audit_grasp_failed_with_insufficient_actions_reports_action_budget() -> None:
    plugin = MockOraclePlugin(seed=0, fail_pick_attempts={1})
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")

    result = run(goal, DeterministicPlanner(), plugin, limits=RunLimits(max_actions=2, max_pick_attempts=2))

    assert result.success is False
    assert result.reason == "action_budget_exhausted"
    steps = [ev for ev in result.events if ev["event_type"] == "step"]
    assert steps[0]["failure_analysis"]["recommended_action"] == "stop_action_budget_exhausted"
