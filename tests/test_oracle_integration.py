"""Integration tests against the real MuJoCo so101-oracle-backend (pinned SHA 234b140)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from orchestrator.cli import build_transfer_goal
from orchestrator.contracts import PINNED_ORACLE_BACKEND_SHA, RunLimits
from orchestrator.goal_resolver import resolve_goal_from_observation
from orchestrator.loop import run
from orchestrator.planners.deterministic import DeterministicPlanner
from plugins.oracle import (
    OraclePluginAdapter,
    SyntheticFirstGraspFaultPlugin,
    SyntheticFirstPlaceObjectLostPlugin,
)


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


@pytest.mark.mujoco
def test_seed0_different_goal_yellow_cube_to_right(tmp_path: Path) -> None:
    plugin = OraclePluginAdapter(seed=0, scenario="tabletop")
    trace_file = tmp_path / "seed0_yellow_to_right.jsonl"
    try:
        obs_res = plugin.invoke_tool("observe", {})
        res = resolve_goal_from_observation("Перенеси жёлтого кубика в правую зону", obs_res.output)
        assert res.goal is not None
        assert res.goal.target_object == "yellow_cube_01"
        result = run(
            res.goal,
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
    assert result.final_verify is not None
    assert result.final_verify["goal_satisfied"] is True


@pytest.mark.mujoco
def test_seed2_green_cube_and_seed4_blue_cube_transfers(tmp_path: Path) -> None:
    for seed, phrase, expected_id, region in (
        (2, "Перенеси зелёного кубика в правую зону", "green_cube_01", "right"),
        (4, "Перенеси синего кубика в правую зону", "blue_cube_01", "right"),
    ):
        plugin = OraclePluginAdapter(seed=seed, scenario="tabletop")
        trace_file = tmp_path / f"seed{seed}_{expected_id}_{region}.jsonl"
        try:
            obs_res = plugin.invoke_tool("observe", {})
            res = resolve_goal_from_observation(phrase, obs_res.output)
            assert res.goal is not None
            assert res.goal.target_object == expected_id
            result = run(
                res.goal,
                DeterministicPlanner(),
                plugin,
                limits=RunLimits(max_actions=6, max_pick_attempts=2, timeout_s=120.0),
                seed=seed,
                scenario="tabletop",
                backend_sha=PINNED_ORACLE_BACKEND_SHA,
                trace_path=trace_file,
            )
        finally:
            plugin.close()

        assert result.success is True
        assert result.reason == "goal_satisfied"
        assert result.final_verify is not None
        assert result.final_verify["goal_satisfied"] is True


@pytest.mark.mujoco
def test_seed4_natural_grasp_failure_recovery_in_mujoco(tmp_path: Path) -> None:
    plugin = OraclePluginAdapter(seed=4, scenario="tabletop")
    trace_file = tmp_path / "seed4_natural_recovery.jsonl"
    goal = build_transfer_goal("Move yellow_cube_01 to left", "yellow_cube_01", "left")
    try:
        result = run(
            goal,
            DeterministicPlanner(),
            plugin,
            limits=RunLimits(max_actions=6, max_pick_attempts=2, timeout_s=120.0),
            seed=4,
            scenario="tabletop",
            backend_sha=PINNED_ORACLE_BACKEND_SHA,
            fault_source=None,
            trace_path=trace_file,
        )
    finally:
        plugin.close()

    assert result.success is True
    assert result.reason == "goal_satisfied"
    assert result.fault_source is None
    assert result.pick_attempts == 2
    assert result.steps_executed == 3
    events = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
    steps = [ev for ev in events if ev["event_type"] == "step"]
    assert [s["tool_call"]["tool"] for s in steps] == ["pick", "pick", "place"]
    assert steps[0]["status"] == "failed"
    assert steps[0]["error"]["code"] == "GRASP_FAILED"
    assert steps[1]["status"] == "completed"
    assert steps[2]["status"] == "completed"
    assert events[-1]["verify"]["goal_satisfied"] is True


@pytest.mark.mujoco
def test_seed3_red_cube_to_left(tmp_path: Path) -> None:
    plugin = OraclePluginAdapter(seed=3, scenario="tabletop")
    trace_file = tmp_path / "seed3_red_to_left.jsonl"
    try:
        goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")
        result = run(
            goal,
            DeterministicPlanner(),
            plugin,
            limits=RunLimits(max_actions=6, max_pick_attempts=2, timeout_s=120.0),
            seed=3,
            scenario="tabletop",
            backend_sha=PINNED_ORACLE_BACKEND_SHA,
            trace_path=trace_file,
        )
    finally:
        plugin.close()

    assert result.success is True
    assert result.reason == "goal_satisfied"
    assert result.final_verify is not None
    assert result.final_verify["goal_satisfied"] is True


@pytest.mark.mujoco
def test_seed0_object_lost_recovery_in_mujoco(tmp_path: Path) -> None:
    base_plugin = OraclePluginAdapter(seed=0, scenario="tabletop")
    plugin = SyntheticFirstPlaceObjectLostPlugin(base_plugin, fail_place_call_number=1)
    trace_file = tmp_path / "seed0_object_lost_recovery.jsonl"
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")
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
    assert result.steps_executed == 4
    assert result.pick_attempts == 2
    events = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
    steps = [ev for ev in events if ev["event_type"] == "step"]
    assert [s["tool_call"]["tool"] for s in steps] == ["pick", "place", "pick", "place"]
    assert steps[1]["error"]["code"] == "OBJECT_LOST"
    assert steps[1]["failure_analysis"]["recommended_action"] == "replan_pick_then_place"
    assert events[-1]["verify"]["goal_satisfied"] is True


@pytest.mark.mujoco
def test_seed0_auto_release_foreign_cube_in_mujoco(tmp_path: Path) -> None:
    plugin = OraclePluginAdapter(seed=0, scenario="tabletop")
    trace_file = tmp_path / "seed0_auto_release.jsonl"
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")
    try:
        # Pre-condition scene: robot physically holds yellow_cube_01 in MuJoCo before goal arrives.
        pre_pick = plugin.invoke_tool("pick", {"target": "yellow_cube_01"})
        assert pre_pick.success is True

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
    assert result.steps_executed == 3
    events = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
    steps = [ev for ev in events if ev["event_type"] == "step"]
    assert [s["tool_call"]["tool"] for s in steps] == ["release", "pick", "place"]
    assert events[-1]["verify"]["goal_satisfied"] is True
