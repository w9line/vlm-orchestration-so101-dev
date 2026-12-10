"""Unit tests for Stage 2: FailureAnalyzer, replanning, OBJECT_LOST, auto-release, and state drift."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from orchestrator.cli import build_transfer_goal, main as cli_main
from orchestrator.contracts import Goal, RunLimits, StepContext
from orchestrator.loop import run
from orchestrator.planners.deterministic import DeterministicPlanner
from plugins.mock import MockOraclePlugin


def test_object_lost_during_place_triggers_replan_even_when_retryable_false(tmp_path: Path) -> None:
    plugin = MockOraclePlugin(seed=0, fail_place_object_lost_attempts={1})
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")
    trace_file = tmp_path / "object_lost.jsonl"

    result = run(
        goal,
        DeterministicPlanner(),
        plugin,
        limits=RunLimits(max_actions=6, max_pick_attempts=2),
        fault_source="injected_adapter_fault",
        trace_path=trace_file,
    )

    assert result.success is True
    assert result.reason == "goal_satisfied"
    assert result.steps_executed == 4
    assert result.pick_attempts == 2
    assert [name for name, _ in plugin.motion_calls] == ["pick", "place", "pick", "place"]
    assert result.final_report is not None
    assert result.final_report.status == "goal_satisfied"
    assert any("OBJECT_LOST" in ev for ev in result.final_report.recovery_events)

    events = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
    steps = [ev for ev in events if ev["event_type"] == "step"]
    assert steps[1]["error"]["code"] == "OBJECT_LOST"
    assert steps[1]["error"]["retryable"] is False
    assert steps[1]["failure_analysis"]["category"] == "recoverable"
    assert steps[1]["failure_analysis"]["recommended_action"] == "replan_pick_then_place"
    assert [s["input_obs_seq"] for s in steps] == [1, 2, 3, 4]
    assert [s["output_obs_seq"] for s in steps] == [2, 3, 4, 5]
    assert any(ev["event_type"] == "plan_updated" for ev in events)


def test_auto_release_foreign_object_and_complete_transfer() -> None:
    plugin = MockOraclePlugin(seed=0, enable_release=True)
    plugin._held_object_id = "green_cube_01"
    plugin._gripper = "holding"
    plugin._objects["green_cube_01"]["held"] = True
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")

    result = run(
        goal,
        DeterministicPlanner(),
        plugin,
        limits=RunLimits(max_actions=6, max_pick_attempts=2),
    )

    assert result.success is True
    assert result.reason == "goal_satisfied"
    assert [name for name, _ in plugin.motion_calls] == ["release", "pick", "place"]
    assert result.plan is not None
    assert result.plan.status == "completed"


def test_state_drift_cube_dropped_between_steps_replans_to_pick() -> None:
    class _DropAfterPickPlugin(MockOraclePlugin):
        def invoke_tool(self, name: str, arguments: dict[str, Any]):
            res = super().invoke_tool(name, arguments)
            # Silently drop object after pick completes so fresh observe sees held=None!
            if name == "pick" and res.success:
                self._held_object_id = None
                self._gripper = "open"
                self._objects["red_cube_01"]["held"] = False
                self._objects["red_cube_01"]["stable"] = True
            return res

    seen_obs_seqs: list[int] = []

    class _SpyPlanner(DeterministicPlanner):
        def choose(self, context: StepContext):
            seen_obs_seqs.append(context.obs_seq)
            return super().choose(context)

    plugin = _DropAfterPickPlugin(seed=0)
    # Allow second pick attempt without drop on second pick? Override drop only on first pick:
    orig_invoke = plugin.invoke_tool
    pick_calls = {"n": 0}

    def _drop_only_first(name: str, arguments: dict[str, Any]):
        if name == "pick":
            pick_calls["n"] += 1
            if pick_calls["n"] == 1:
                return orig_invoke(name, arguments)
            return MockOraclePlugin.invoke_tool(plugin, name, arguments)
        return MockOraclePlugin.invoke_tool(plugin, name, arguments)

    plugin.invoke_tool = _drop_only_first  # type: ignore[method-assign]
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")

    result = run(goal, _SpyPlanner(), plugin, limits=RunLimits(max_actions=6, max_pick_attempts=2))

    assert result.success is True
    assert seen_obs_seqs == [1, 2, 3]
    assert [name for name, _ in plugin.motion_calls] == ["pick", "pick", "place"]


def test_state_drift_external_completion_stops_without_extra_motion() -> None:
    class _ExternalHelperPlugin(MockOraclePlugin):
        def invoke_tool(self, name: str, arguments: dict[str, Any]):
            res = super().invoke_tool(name, arguments)
            if name == "pick" and res.success:
                # External actor moves cube directly to left and opens gripper before observe()
                self._held_object_id = None
                self._gripper = "open"
                self._objects["red_cube_01"]["region"] = "left"
                self._objects["red_cube_01"]["held"] = False
                self._objects["red_cube_01"]["stable"] = True
            return res

    plugin = _ExternalHelperPlugin(seed=0)
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")
    result = run(goal, DeterministicPlanner(), plugin)

    assert result.success is True
    assert result.steps_executed == 1
    assert [name for name, _ in plugin.motion_calls] == ["pick"]


def test_blank_target_object_in_goal_is_blocked_without_motion() -> None:
    plugin = MockOraclePlugin(seed=0)
    filter_only_goal = Goal(
        instruction="Move some red cube to left",
        predicate={"all": [{"predicate": "all_in_region", "filter": {"color": "red"}, "region": "left"}]},
    )

    result = run(filter_only_goal, DeterministicPlanner(), plugin)

    assert result.success is False
    assert result.reason == "ambiguous_goal"
    assert plugin.motion_calls == []
    assert result.final_report is not None
    assert result.final_report.status == "failed"


def test_cli_multi_goal_blue_cube_to_right_succeeds(capsys) -> None:
    exit_code = cli_main(
        ["--instruction", "Перенеси синего кубика в правую зону", "--backend", "mock", "--seed", "0"]
    )
    payload = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert payload["success"] is True
    assert payload["reason"] == "goal_satisfied"
    assert payload["final_report"]["status"] == "goal_satisfied"
    assert "blue_cube_01" in payload["final_report"]["headline"]


def test_already_satisfied_goal_finishes_in_zero_steps() -> None:
    plugin = MockOraclePlugin(seed=0, initial_region="left")
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")

    result = run(goal, DeterministicPlanner(), plugin)

    assert result.success is True
    assert result.reason == "goal_satisfied"
    assert result.steps_executed == 0
    assert plugin.motion_calls == []
    assert [name for name, _ in plugin.calls] == ["observe", "verify"]


def test_strict_call_order_observe_verify_around_every_motion() -> None:
    plugin = MockOraclePlugin(seed=0, initial_region="center")
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")

    result = run(goal, DeterministicPlanner(), plugin)

    assert result.success is True
    assert [name for name, _ in plugin.calls] == [
        "observe",
        "verify",
        "pick",
        "observe",
        "verify",
        "place",
        "observe",
        "verify",
    ]


def test_release_precondition_blocks_release_on_empty_gripper() -> None:
    from orchestrator.contracts import Decision

    class _AlwaysReleasePlanner:
        mode = "deterministic"

        def choose(self, context: StepContext) -> Decision:
            return Decision.tool_call("release", {})

    plugin = MockOraclePlugin(seed=0, enable_release=True)
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")

    result = run(goal, _AlwaysReleasePlanner(), plugin)

    assert result.success is False
    assert result.reason == "invalid_state_precondition"
    assert plugin.motion_calls == []


def test_cli_duplicate_color_and_missing_target_refuse_without_motion(monkeypatch, capsys) -> None:
    from plugins import mock as mock_mod

    def _dup_plugin_factory(*, seed: int = 0, enable_release: bool = True):
        return MockOraclePlugin(
            seed=seed,
            enable_release=enable_release,
            extra_objects=[
                {
                    "id": "red_cube_02",
                    "name": "red cube 2",
                    "kind": "cube",
                    "color": "red",
                    "region": "center",
                    "held": False,
                    "stable": True,
                    "position_m": [0.22, 0.04, 0.02],
                }
            ],
        )

    monkeypatch.setattr(mock_mod, "MockOraclePlugin", _dup_plugin_factory)

    code_ambig = cli_main(["--instruction", "Move red cube to left", "--backend", "mock"])
    payload_ambig = json.loads(capsys.readouterr().out)
    assert code_ambig == 2
    assert payload_ambig["reason"] == "ambiguous_goal"
    assert set(payload_ambig["candidates"]) == {"red_cube_01", "red_cube_02"}
    assert payload_ambig["steps_executed"] == 0

    code_missing = cli_main(["--instruction", "Move purple cube to left", "--backend", "mock"])
    payload_missing = json.loads(capsys.readouterr().out)
    assert code_missing == 2
    assert payload_missing["reason"] == "target_not_found"
    assert payload_missing["steps_executed"] == 0
