"""Fast dependency-free unit tests for contracts, schema validation, deterministic loop, and CLI."""
from __future__ import annotations

import json
from pathlib import Path

from orchestrator.cli import build_transfer_goal, main as cli_main, parse_instruction_to_goal
from orchestrator.contracts import Decision, RunLimits, StepContext
from orchestrator.loop import run
from orchestrator.planners.deterministic import DeterministicPlanner
from plugins.mock import MockOraclePlugin


class _FixedDecisionPlanner:
    mode = "deterministic"

    def __init__(self, decision: Decision) -> None:
        self._decision = decision

    def choose(self, context: StepContext) -> Decision:
        return self._decision


def test_unknown_tool_is_blocked_before_plugin_dispatch() -> None:
    plugin = MockOraclePlugin()
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")
    planner = _FixedDecisionPlanner(Decision.tool_call("teleport", {"target": "red_cube_01"}))

    result = run(goal, planner, plugin, limits=RunLimits(max_actions=4, max_pick_attempts=2))

    assert result.success is False
    assert result.reason == "unknown_tool"
    assert result.steps_executed == 0
    assert plugin.motion_calls == []
    assert all(name in {"observe", "verify"} for name, _ in plugin.calls)


def test_disallowed_admin_or_extra_fields_blocked_before_dispatch() -> None:
    plugin = MockOraclePlugin()
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")

    # Extra field rejected by additionalProperties: false
    planner_extra = _FixedDecisionPlanner(
        Decision.tool_call("pick", {"target": "red_cube_01", "force": 999})
    )
    res_extra = run(goal, planner_extra, plugin)
    assert res_extra.success is False
    assert res_extra.reason == "invalid_arguments"
    assert plugin.motion_calls == []

    # Admin reset not in allowed motion tools
    planner_reset = _FixedDecisionPlanner(Decision.tool_call("reset", {"seed": 0}))
    res_reset = run(goal, planner_reset, plugin)
    assert res_reset.success is False
    assert res_reset.reason == "unknown_tool"
    assert plugin.motion_calls == []


def test_deterministic_mock_transfer_succeeds_and_writes_jsonl_trace(tmp_path: Path) -> None:
    plugin = MockOraclePlugin(seed=0, initial_region="center")
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")
    trace_file = tmp_path / "transfer.jsonl"

    result = run(
        goal,
        DeterministicPlanner(),
        plugin,
        limits=RunLimits(max_actions=6, max_pick_attempts=2),
        seed=0,
        backend_sha="mock",
        trace_path=trace_file,
    )

    assert result.success is True
    assert result.reason == "goal_satisfied"
    assert result.steps_executed == 2
    assert result.pick_attempts == 1
    assert [name for name, _ in plugin.motion_calls] == ["pick", "place"]

    lines = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
    initial_check = next(ev for ev in lines if ev["event_type"] == "initial_check")
    assert initial_check["verify"]["goal_satisfied"] is False
    assert lines[0]["event_type"] == "tool_catalog"
    assert any(ev["event_type"] == "plan_created" for ev in lines)
    assert lines[-1]["event_type"] == "final"
    assert lines[-1]["success"] is True
    assert lines[-1]["verify"]["goal_satisfied"] is True


def test_verify_unknown_status_is_never_counted_as_success() -> None:
    plugin = MockOraclePlugin(verify_status_override="unknown")
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")

    result = run(goal, DeterministicPlanner(), plugin, limits=RunLimits(max_actions=2, max_pick_attempts=2))

    assert result.success is False
    assert result.final_verify is not None
    assert result.final_verify["status"] == "unknown"
    assert result.final_verify["goal_satisfied"] is False


def test_verify_requires_confirmed_gripper_release() -> None:
    plugin = MockOraclePlugin(keep_holding_after_place=True)
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")

    result = run(goal, DeterministicPlanner(), plugin, limits=RunLimits(max_actions=2, max_pick_attempts=2))

    assert result.success is False
    assert result.final_verify is not None
    assert result.final_verify["gripper_released"] is False
    assert result.final_verify["goal_satisfied"] is False


def test_cli_ambiguous_instruction_refuses_without_motion(capsys) -> None:
    assert parse_instruction_to_goal("Move something somewhere") is None
    exit_code = cli_main(["--instruction", "Move something somewhere", "--backend", "mock"])
    captured = capsys.readouterr()
    payload = json.loads(captured.out)

    assert exit_code == 2
    assert payload["success"] is False
    assert payload["reason"] == "ambiguous_goal"
    assert payload["steps_executed"] == 0


def test_cli_mock_transfer_returns_zero(tmp_path: Path, capsys) -> None:
    trace_file = tmp_path / "cli_mock.jsonl"
    exit_code = cli_main(
        [
            "--instruction",
            "Move red_cube_01 to left",
            "--backend",
            "mock",
            "--seed",
            "0",
            "--trace-out",
            str(trace_file),
        ]
    )
    captured = capsys.readouterr()
    payload = json.loads(captured.out)

    assert exit_code == 0
    assert payload["success"] is True
    assert payload["reason"] == "goal_satisfied"
    assert trace_file.exists()
