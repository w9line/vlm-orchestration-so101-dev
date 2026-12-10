"""Stage 2 tests for the nested two-loop six-role orchestrator (`orchestrator/workflow.py`)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from orchestrator import cli
from orchestrator.contracts import ErrorInfo, ToolResult
from orchestrator.roles import (
    DeterministicRoleDecider,
    MissionAssessment,
    RecoveryDecision,
    RoleRequest,
    RoleResult,
    SubtaskSpec,
    TaskPlan,
    WorkflowLimits,
)
from orchestrator.workflow import run_workflow
from plugins.mock import MockOraclePlugin


class _StubDecider(DeterministicRoleDecider):
    """DeterministicRoleDecider with per-call overrides for adversarial workflow tests."""

    def __init__(self, overrides: dict[str, Any] | None = None) -> None:
        self._overrides = overrides or {}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def decide(self, role: Any, context: RoleRequest) -> RoleResult:
        self.calls.append((role, dict(context.payload)))
        handler = self._overrides.get(role)
        if handler is not None:
            custom = handler(context, len([c for c in self.calls if c[0] == role]))
            if custom is not None:
                return RoleResult(role=role, model="stub_roles", parsed=custom, latency_ms=0.1)
        return super().decide(role, context)


def test_workflow_nominal_single_transfer_does_not_call_recovery(tmp_path: Path) -> None:
    plugin = MockOraclePlugin(seed=0, enable_release=True)
    decider = _StubDecider()
    trace = tmp_path / "roles_nominal.jsonl"

    res = run_workflow("Move red_cube_01 to left", decider, plugin, trace_path=trace)
    assert res.success is True
    assert res.reason == "goal_satisfied"
    assert res.steps_executed == 2
    assert res.pick_attempts == 1
    roles_called = [r for r, _ in decider.calls]
    assert "recovery" not in roles_called
    assert {"decompose", "tool_plan", "step_verify", "subtask_verify", "mission_verify"}.issubset(set(roles_called))

    # Role 3 (step_verify) must receive both state_before (input_obs_seq) and state_after (obs_seq).
    step_verify_payloads = [p for r, p in decider.calls if r == "step_verify"]
    assert len(step_verify_payloads) == 2
    for sv_payload in step_verify_payloads:
        assert "state_before" in sv_payload and "state_after" in sv_payload
        assert sv_payload["obs_seq"] == sv_payload["input_obs_seq"] + 1
    assert step_verify_payloads[0]["state_before"]["held_object_id"] is None
    assert step_verify_payloads[0]["state_after"]["held_object_id"] == "red_cube_01"

    lines = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines() if line.strip()]
    role_events = [e for e in lines if e["event_type"] == "role_decision"]
    assert role_events
    assert all("obs_seq" in e and "task_plan_version" in e and "tool_plan_version" in e for e in role_events)


def test_workflow_swapped_or_partial_task_plan_rejected_before_any_motion() -> None:
    plugin = MockOraclePlugin(seed=0, enable_release=True)

    # Instruction asks red first, then blue; Role 1 swaps order -> must block before pick/place/release.
    swapped_plan = TaskPlan(
        status="ok",
        task_plan_version=1,
        subtasks=(
            SubtaskSpec("s1", "Move blue cube to right", "blue_cube_01", {"kind": "region", "region": "right"}),
            SubtaskSpec("s2", "Move red cube to left", "red_cube_01", {"kind": "region", "region": "left"}),
        ),
        reason="ordered_multi_transfer",
    )
    decider = _StubDecider(overrides={"decompose": lambda _ctx, _n: swapped_plan})
    res = run_workflow("Move red cube to left, then blue cube to right", decider, plugin)
    assert res.success is False
    assert res.reason == "task_plan_mismatch"
    assert res.steps_executed == 0
    assert plugin.motion_calls == []

    # Role 1 drops second subtask -> also blocked before motion.
    partial_plan = TaskPlan(
        status="ok",
        task_plan_version=1,
        subtasks=(SubtaskSpec("s1", "Move red cube to left", "red_cube_01", {"kind": "region", "region": "left"}),),
        reason="single_transfer",
    )
    decider2 = _StubDecider(overrides={"decompose": lambda _ctx, _n: partial_plan})
    res2 = run_workflow("Move red cube to left and blue cube to right", decider2, plugin)
    assert res2.success is False
    assert res2.reason == "task_plan_mismatch"
    assert plugin.motion_calls == []


def test_workflow_object_lost_forces_replan_even_if_recovery_suggests_retry_step() -> None:
    plugin = MockOraclePlugin(seed=0, fail_place_object_lost_attempts={1}, enable_release=True)
    # Malicious/confused Role 4 suggests retry_step after OBJECT_LOST on place (with empty gripper!).
    decider = _StubDecider(
        overrides={
            "recovery": lambda _ctx, _n: RecoveryDecision(
                action="retry_step",
                reason_code="naive_retry_place",
                suggested_tool_hint="place",
            )
        }
    )
    res = run_workflow("Move red_cube_01 to left", decider, plugin)
    assert res.success is True
    assert res.reason == "goal_satisfied"
    # Must NOT execute two places in a row with empty gripper: pick -> place(failed) -> pick -> place(ok).
    assert [name for name, _ in plugin.motion_calls] == ["pick", "place", "pick", "place"]


def test_workflow_drift_of_first_cube_after_second_transfer_blocks_false_success_and_recovers() -> None:
    class _DriftPlugin(MockOraclePlugin):
        def __init__(self) -> None:
            super().__init__(seed=0, enable_release=True)
            self._drifted_once = False

        def invoke_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
            res = super().invoke_tool(name, arguments)
            # When placing blue_cube_01 in right, accidentally bump red_cube_01 back to center!
            if name == "place" and res.success and not self._drifted_once:
                if res.output.get("placed_object_id") == "blue_cube_01":
                    self._drifted_once = True
                    self._objects["red_cube_01"]["region"] = "center"
            return res

    # Case A: Role 5 tries to say "complete" falsely despite drift -> controller blocks with false_success_blocked!
    plugin_a = _DriftPlugin()
    decider_false = _StubDecider(
        overrides={
            "mission_verify": lambda _ctx, _n: MissionAssessment(
                decision="complete",
                reason_code="looks_done",
                summary="Incorrectly assumed complete.",
            )
        }
    )
    res_a = run_workflow("Move red_cube_01 to left, then blue_cube_01 to right", decider_false, plugin_a)
    assert res_a.success is False
    assert res_a.reason == "false_success_blocked"

    # Case B: Controller catches drift, re-queues red_cube_01 (even if Role 1 assigns new subtask_id!) and succeeds within budget.
    plugin_b = _DriftPlugin()

    def _replan_new_id(ctx: RoleRequest, call_num: int) -> TaskPlan | None:
        if call_num == 2:
            return TaskPlan(
                status="ok",
                task_plan_version=int(ctx.payload.get("task_plan_version", 2)),
                subtasks=(
                    SubtaskSpec(
                        subtask_id="brand_new_id_99",  # changing ID must NOT reset pick budget!
                        instruction="Move red_cube_01 to left",
                        target_object="red_cube_01",
                        destination={"kind": "region", "region": "left"},
                    ),
                ),
                reason="requeue_drifted",
            )
        return None

    decider_ok = _StubDecider(overrides={"decompose": _replan_new_id})
    res_b = run_workflow("Move red_cube_01 to left, then blue_cube_01 to right", decider_ok, plugin_b)
    assert res_b.success is True
    assert res_b.reason == "goal_satisfied"
    assert [t[0] for t in plugin_b.motion_calls] == ["pick", "place", "pick", "place", "pick", "place"]


def test_workflow_replanning_does_not_reset_monotonic_pick_budget() -> None:
    class _DriftAndFailPlugin(MockOraclePlugin):
        def __init__(self) -> None:
            super().__init__(seed=0, fail_pick_attempts={1, 4}, enable_release=True)
            self._drifted_once = False

        def invoke_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
            res = super().invoke_tool(name, arguments)
            if name == "place" and res.success and res.output.get("placed_object_id") == "blue_cube_01" and not self._drifted_once:
                self._drifted_once = True
                self._objects["red_cube_01"]["region"] = "center"
            return res

    # red_cube_01 already spent 2 pick attempts in subtask 1 (max_pick_attempts_per_goal=2).
    # Even when outer replan emits new subtask_id='re_red_99', controller blocks another pick!
    plugin = _DriftAndFailPlugin()
    decider = _StubDecider(
        overrides={
            "decompose": lambda ctx, n: (
                TaskPlan(
                    status="ok",
                    task_plan_version=int(ctx.payload.get("task_plan_version", 2)),
                    subtasks=(
                        SubtaskSpec("re_red_99", "Move red_cube_01 to left", "red_cube_01", {"kind": "region", "region": "left"}),
                    ),
                    reason="replan_drifted",
                )
                if n == 2
                else None
            )
        }
    )
    res = run_workflow(
        "Move red_cube_01 to left, then blue_cube_01 to right",
        decider,
        plugin,
        limits=WorkflowLimits(max_actions=12, max_pick_attempts_per_goal=2, max_task_replans=2),
    )
    assert res.success is False
    assert res.reason == "pick_budget_exhausted"


def test_workflow_hard_stop_terminates_without_calling_step_verify_or_recovery() -> None:
    # Exhaust pick attempts on step 1 -> FailureAnalyzer marks fatal -> no Role 3 or Role 4 call!
    plugin = MockOraclePlugin(seed=0, fail_pick_attempts={1}, enable_release=True)
    decider = _StubDecider()
    res = run_workflow(
        "Move red_cube_01 to left",
        decider,
        plugin,
        limits=WorkflowLimits(max_actions=6, max_pick_attempts_per_goal=1),
    )
    assert res.success is False
    assert res.reason == "pick_budget_exhausted"
    roles_called = [r for r, _ in decider.calls]
    assert "step_verify" not in roles_called
    assert "recovery" not in roles_called


def test_workflow_unknown_action_exception_verifies_full_mission_before_stopping() -> None:
    class _ExplodingPlacePlugin(MockOraclePlugin):
        def invoke_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
            self.calls.append((name, dict(arguments)))
            if name == "place":
                raise RuntimeError("socket reset mid-place")
            self.calls.pop()
            return super().invoke_tool(name, arguments)

    plugin = _ExplodingPlacePlugin(seed=0, enable_release=True)
    decider = _StubDecider()
    res = run_workflow("Move red_cube_01 to left, then blue_cube_01 to right", decider, plugin)
    assert res.success is False
    assert res.reason == "action_execution_error"
    assert res.steps_executed == 2
    assert [c[0] for c in plugin.calls if c[0] in {"pick", "place", "release"}] == ["pick", "place"]
    # Post-exception verify checked the full mission predicate (both red_cube_01 and blue_cube_01).
    last_verify = [args for name, args in plugin.calls if name == "verify"][-1]
    verified_objects = {leaf.get("object") for leaf in last_verify["predicate"]["all"] if "object" in leaf}
    assert verified_objects == {"red_cube_01", "blue_cube_01"}


def test_workflow_closed_empty_gripper_and_false_subtask_complete_are_blocked() -> None:
    class _ClosedEmptyGripperVerifyPlugin(MockOraclePlugin):
        def invoke_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
            res = super().invoke_tool(name, arguments)
            if name == "place" and res.success:
                # Physical gripper closed empty (held_object_id=None, gripper='closed'): verify will report unsatisfied.
                self._gripper = "closed"
            if name == "verify":
                pred = arguments["predicate"]
                # Match real OracleBackend rule: gripper_empty requires gripper == "open".
                if self._gripper != "open":
                    return ToolResult(
                        action_id=res.action_id,
                        tool="verify",
                        success=True,
                        status="completed",
                        duration_ms=0.5,
                        output={"success": False, "status": "unsatisfied"},
                    )
            return res

    from orchestrator.roles import StepAssessment, SubtaskAssessment

    plugin = _ClosedEmptyGripperVerifyPlugin(seed=0, enable_release=True)
    # Models mistakenly claim passed / complete despite verify unsatisfied -> controller blocks false success!
    decider = _StubDecider(
        overrides={
            "step_verify": lambda _c, _n: StepAssessment(
                status="passed",
                reason_code="placed",
                evidence=("cube_in_left",),
                state_matches_expected=True,
            ),
            "subtask_verify": lambda _c, _n: SubtaskAssessment(
                decision="complete",
                reason_code="done",
                unmet_condition=None,
            ),
        }
    )
    res = run_workflow("Move red_cube_01 to left", decider, plugin)
    assert res.success is False
    assert res.reason == "false_success_blocked"


@pytest.mark.mujoco
def test_workflow_mujoco_nominal_ordered_two_transfers_and_fault_recovery(tmp_path: Path) -> None:
    from plugins.oracle import OraclePluginAdapter, SyntheticFirstGraspFaultPlugin

    # 1. Nominal 1-cube transfer in MuJoCo (Role 4 not called).
    p1 = OraclePluginAdapter(seed=0)
    try:
        d1 = _StubDecider()
        trace1 = tmp_path / "mujoco_roles_nominal.jsonl"
        r1 = run_workflow("Move red_cube_01 to left", d1, p1, trace_path=trace1)
        assert r1.success is True
        assert r1.reason == "goal_satisfied"
        assert "recovery" not in [r for r, _ in d1.calls]
    finally:
        p1.close()

    # 2. Two ordered transfers in real MuJoCo (red -> left, then yellow -> right).
    p2 = OraclePluginAdapter(seed=0)
    try:
        d2 = _StubDecider()
        trace2 = tmp_path / "mujoco_roles_two_cubes.jsonl"
        r2 = run_workflow(
            "Move red_cube_01 to left, then move yellow_cube_01 to right",
            d2,
            p2,
            trace_path=trace2,
        )
        assert r2.success is True
        assert r2.reason == "goal_satisfied"
        assert r2.steps_executed == 4
        lines2 = [json.loads(x) for x in trace2.read_text(encoding="utf-8").splitlines() if x.strip()]
        steps2 = [e for e in lines2 if e["event_type"] == "step"]
        assert [s["tool_call"]["arguments"] for s in steps2] == [
            {"target": "red_cube_01"},
            {"destination": {"kind": "region", "region": "left"}},
            {"target": "yellow_cube_01"},
            {"destination": {"kind": "region", "region": "right"}},
        ]
    finally:
        p2.close()

    # 3. Injected first grasp failure recovery in real MuJoCo.
    p3 = SyntheticFirstGraspFaultPlugin(OraclePluginAdapter(seed=0))
    try:
        d3 = _StubDecider()
        trace3 = tmp_path / "mujoco_roles_grasp_recovery.jsonl"
        r3 = run_workflow(
            "Move red_cube_01 to left",
            d3,
            p3,
            fault_source="injected_adapter_fault",
            trace_path=trace3,
        )
        assert r3.success is True
        assert r3.reason == "goal_satisfied"
        assert r3.pick_attempts == 2
        assert "recovery" in [r for r, _ in d3.calls]
    finally:
        p3.close()


def test_cli_roles_mode_mock_runs_cleanly(tmp_path: Path) -> None:
    trace = tmp_path / "cli_roles.jsonl"
    code = cli.main(
        [
            "--instruction",
            "Move red_cube_01 to left",
            "--backend",
            "mock",
            "--planner",
            "deterministic",
            "--orchestrator-mode",
            "roles",
            "--trace-out",
            str(trace),
        ]
    )
    assert code == 0
    assert trace.exists()


def test_workflow_emits_safe_diagnostics_to_trace_on_step_verify_format_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from orchestrator.roles import RoleRoutingConfig, VLMRoleClient

    plugin = MockOraclePlugin(seed=0, enable_release=True)
    monkeypatch.setenv("ROUTERAI_API_KEY", "test-key")
    cfg = RoleRoutingConfig.from_env(profile="routerai").with_override("step_verify", frame_mode="none")
    raw_leak = "RAW_LEAK_MARKER_SHOULD_NOT_APPEAR"

    def _transport(_url: str, payload: dict[str, Any], _headers: dict[str, str], _timeout: float) -> dict[str, Any]:
        sys_prompt = payload["messages"][0]["content"]
        if sys_prompt.startswith("Role 1:"):
            out: Any = {
                "status": "ok",
                "task_plan_version": 1,
                "subtasks": [
                    {
                        "subtask_id": "s1",
                        "instruction": "Move red_cube_01 to left",
                        "target_object": "red_cube_01",
                        "destination": {"kind": "region", "region": "left"},
                    }
                ],
                "reason": "single_transfer",
            }
            fr = "stop"
        elif sys_prompt.startswith("Role 2:"):
            out = {
                "status": "ok",
                "subtask_id": "s1",
                "tool_plan_version": 1,
                "base_obs_seq": 1,
                "steps": [
                    {"tool": "pick", "arguments": {"target": "red_cube_01"}, "expected_postcondition": "holding_target"},
                    {"tool": "place", "arguments": {"destination": {"kind": "region", "region": "left"}}, "expected_postcondition": "object_in_region_released"},
                ],
                "reason": "pick_and_place",
            }
            fr = "stop"
        else:
            # Force Role 3 (step_verify) to fail twice with truncated output (finish_reason='length').
            return {
                "choices": [{"finish_reason": "length", "message": {"content": '{"status":"passed","evidence":["' + raw_leak}}]
            }
        return {"choices": [{"finish_reason": fr, "message": {"content": json.dumps(out)}}]}

    decider = VLMRoleClient(cfg, transport=_transport, max_format_repairs=1)
    trace = tmp_path / "failed_step_verify_trace.jsonl"
    res = run_workflow("Move red_cube_01 to left", decider, plugin, trace_path=trace)
    assert res.success is False
    assert res.reason == "invalid_role_output"

    raw_text = trace.read_text(encoding="utf-8")
    assert raw_leak not in raw_text
    events = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    failed_roles = [e for e in events if e["event_type"] == "role_decision" and e.get("status") == "failed"]
    assert len(failed_roles) == 1
    ev = failed_roles[0]
    assert ev["role"] == "step_verify"
    assert ev["reason"] == "invalid_role_output"
    assert ev["error_code"] == "json_decode_error"
    assert ev["attempts_made"] == 2
    assert ev["format_repairs"] == 1
    assert [d["attempt"] for d in ev["attempt_diagnostics"]] == [1, 2]
    assert all(d["finish_reason"] == "length" for d in ev["attempt_diagnostics"])
