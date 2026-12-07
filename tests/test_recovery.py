"""Regression tests for bounded recovery, budget exhaustion, unavailable observation, and verify edge cases."""
from __future__ import annotations

import json
from pathlib import Path

from orchestrator.cli import build_transfer_goal
from orchestrator.contracts import RunLimits
from orchestrator.loop import run
from orchestrator.planners.deterministic import DeterministicPlanner
from plugins.mock import MockOraclePlugin
from plugins.oracle import SyntheticFirstGraspFaultPlugin


def test_recovery_after_injected_first_grasp_failure(tmp_path: Path) -> None:
    base = MockOraclePlugin(seed=0, initial_region="right")
    plugin = SyntheticFirstGraspFaultPlugin(base, fail_pick_call_number=1)
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")
    trace_file = tmp_path / "recovery.jsonl"

    result = run(
        goal,
        DeterministicPlanner(),
        plugin,
        limits=RunLimits(max_actions=6, max_pick_attempts=2),
        seed=0,
        backend_sha="mock",
        fault_source="injected_adapter_fault",
        trace_path=trace_file,
    )

    assert result.success is True
    assert result.reason == "goal_satisfied"
    assert result.steps_executed == 3
    assert result.pick_attempts == 2
    assert result.fault_source == "injected_adapter_fault"

    events = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
    steps = [ev for ev in events if ev["event_type"] == "step"]
    assert [s["tool_call"]["tool"] for s in steps] == ["pick", "pick", "place"]
    assert steps[0]["status"] == "failed"
    assert steps[0]["error"]["code"] == "GRASP_FAILED"
    assert steps[0]["error"]["retryable"] is True
    assert steps[0]["error"]["details"]["synthetic_interface_fault"] is True
    assert steps[0]["fault_source"] == "injected_adapter_fault"
    assert steps[0]["observation"]["held_object_id"] is None
    assert steps[1]["status"] == "completed"
    assert steps[1]["observation"]["held_object_id"] == "red_cube_01"
    assert steps[2]["status"] == "completed"
    assert steps[2]["verify"]["goal_satisfied"] is True


def test_repeated_grasp_failure_stops_at_pick_budget() -> None:
    plugin = MockOraclePlugin(seed=0, fail_pick_attempts={1, 2})
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")

    result = run(
        goal,
        DeterministicPlanner(),
        plugin,
        limits=RunLimits(max_actions=6, max_pick_attempts=2),
        fault_source="injected_adapter_fault",
    )

    assert result.success is False
    assert result.reason == "pick_budget_exhausted"
    assert result.pick_attempts == 2
    assert result.steps_executed == 2
    assert [name for name, _ in plugin.motion_calls] == ["pick", "pick"]


def test_unavailable_post_action_observation_terminates_cleanly() -> None:
    plugin = MockOraclePlugin(seed=0, fail_observe_after_step=1)
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")

    result = run(
        goal,
        DeterministicPlanner(),
        plugin,
        limits=RunLimits(max_actions=6, max_pick_attempts=2),
    )

    assert result.success is False
    assert result.reason == "backend_unavailable"
    assert result.steps_executed == 1


def test_action_budget_exhausted_differs_from_planner_stop() -> None:
    plugin = MockOraclePlugin(seed=0)
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")

    result = run(
        goal,
        DeterministicPlanner(),
        plugin,
        limits=RunLimits(max_actions=1, max_pick_attempts=2),
    )

    assert result.success is False
    assert result.reason == "action_budget_exhausted"
    assert result.steps_executed == 1


def test_success_on_final_allowed_action_counts_as_success() -> None:
    # Exact budget: 3 actions (failed pick, retry pick, place) and 2 pick attempts
    base = MockOraclePlugin(seed=0)
    plugin = SyntheticFirstGraspFaultPlugin(base, fail_pick_call_number=1)
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")

    result = run(
        goal,
        DeterministicPlanner(),
        plugin,
        limits=RunLimits(max_actions=3, max_pick_attempts=2),
        fault_source="injected_adapter_fault",
    )

    assert result.success is True
    assert result.reason == "goal_satisfied"
    assert result.steps_executed == 3
    assert result.pick_attempts == 2


def test_negative_verify_prevents_false_success() -> None:
    plugin = MockOraclePlugin(seed=0, verify_status_override="unsatisfied")
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")

    result = run(
        goal,
        DeterministicPlanner(),
        plugin,
        limits=RunLimits(max_actions=2, max_pick_attempts=2),
    )

    assert result.success is False
    assert result.reason == "action_budget_exhausted"
    assert result.final_verify is not None
    assert result.final_verify["status"] == "unsatisfied"
    assert result.final_verify["goal_satisfied"] is False


def test_no_blind_retry_when_gripper_holds_other_object() -> None:
    plugin = MockOraclePlugin(seed=0)
    # Simulate gripper already holding a different cube before loop starts.
    plugin._held_object_id = "green_cube_01"
    plugin._gripper = "holding"
    plugin._objects["green_cube_01"]["held"] = True
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")

    result = run(goal, DeterministicPlanner(), plugin, limits=RunLimits(max_actions=6, max_pick_attempts=2))

    assert result.success is False
    assert result.reason == "gripper_occupied_other_object"
    assert result.steps_executed == 0
    assert plugin.motion_calls == []
