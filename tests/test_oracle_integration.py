"""Integration tests against the real MuJoCo so101-oracle-backend (pinned SHA 234b140)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from orchestrator.cli import build_transfer_goal
from orchestrator.contracts import PINNED_ORACLE_BACKEND_SHA, RunLimits
from orchestrator.loop import run
from orchestrator.planners.deterministic import DeterministicPlanner
from plugins.oracle import OraclePluginAdapter, SyntheticFirstGraspFaultPlugin


@pytest.mark.mujoco
def test_seed0_nominal_red_cube_transfer_to_left(tmp_path: Path) -> None:
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")
    trace_file = tmp_path / "seed0_nominal.jsonl"
    plugin = OraclePluginAdapter(seed=0, scenario="tabletop")
    try:
        result = run(
            goal,
            DeterministicPlanner(),
            plugin,
            limits=RunLimits(max_actions=6, max_pick_attempts=2, timeout_s=120.0),
            seed=0,
            scenario="tabletop",
            backend_sha=PINNED_ORACLE_BACKEND_SHA,
            trace_path=trace_file,
        )
    finally:
        plugin.close()

    assert result.success is True
    assert result.reason == "goal_satisfied"
    assert result.steps_executed == 2
    assert result.pick_attempts == 1
    assert result.final_verify is not None
    assert result.final_verify["goal_satisfied"] is True
    assert result.final_verify["gripper_released"] is True

    events = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
    initial_check = next(ev for ev in events if ev["event_type"] == "initial_check")
    assert initial_check["verify"]["goal_satisfied"] is False
    step_tools = [ev["tool_call"]["tool"] for ev in events if ev["event_type"] == "step"]
    assert step_tools == ["pick", "place"]
    assert events[-1]["event_type"] == "final"
    assert events[-1]["verify"]["goal_satisfied"] is True


@pytest.mark.mujoco
def test_seed0_recovery_after_injected_first_grasp_failure(tmp_path: Path) -> None:
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")
    trace_file = tmp_path / "seed0_injected_fault_recovery.jsonl"
    base_plugin = OraclePluginAdapter(seed=0, scenario="tabletop")
    plugin = SyntheticFirstGraspFaultPlugin(base_plugin, fail_pick_call_number=1)
    try:
        result = run(
            goal,
            DeterministicPlanner(),
            plugin,
            limits=RunLimits(max_actions=6, max_pick_attempts=2, timeout_s=120.0),
            seed=0,
            scenario="tabletop",
            backend_sha=PINNED_ORACLE_BACKEND_SHA,
            fault_source="injected_adapter_fault",
            trace_path=trace_file,
        )
    finally:
        plugin.close()

    assert result.success is True
    assert result.reason == "goal_satisfied"
    assert result.steps_executed == 3
    assert result.pick_attempts == 2
    assert result.fault_source == "injected_adapter_fault"
    assert result.final_verify is not None
    assert result.final_verify["goal_satisfied"] is True
    assert result.final_verify["gripper_released"] is True

    events = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
    steps = [ev for ev in events if ev["event_type"] == "step"]
    assert [s["tool_call"]["tool"] for s in steps] == ["pick", "pick", "place"]
    assert steps[0]["status"] == "failed"
    assert steps[0]["error"]["code"] == "GRASP_FAILED"
    assert steps[0]["error"]["details"]["synthetic_interface_fault"] is True
    assert steps[1]["status"] == "completed"
    assert steps[2]["status"] == "completed"
    assert events[-1]["verify"]["goal_satisfied"] is True
