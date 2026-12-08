"""Unit and MuJoCo tests for matched-scene benchmark comparison runner (`benchmarks/compare.py`)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.compare import main as compare_main
from benchmarks.compare import run_comparison_suite


def test_benchmark_compare_mock_matched_grasp_failure(tmp_path: Path) -> None:
    out_jsonl = tmp_path / "compare.jsonl"
    summary_json = tmp_path / "summary.json"
    rows, summary = run_comparison_suite(
        seeds=[0],
        modes=["fixed", "deterministic", "deterministic_roles"],
        fault_mode="grasp_failed",
        backend="mock",
        out_jsonl=out_jsonl,
        summary_out=summary_json,
    )
    assert len(rows) == 3
    by_mode = {r["mode"]: r for r in rows}

    # Fixed plan fails after GRASP_FAILED because it attempts blind place on empty gripper.
    assert by_mode["fixed"]["success"] is False
    assert by_mode["fixed"]["goal_satisfied"] is False

    # Adaptive deterministic and six-role modes recover cleanly on the exact same matched fault & seed.
    assert by_mode["deterministic"]["success"] is True
    assert by_mode["deterministic"]["goal_satisfied"] is True
    assert by_mode["deterministic"]["gripper_released"] is True
    assert by_mode["deterministic"]["fault_source"] == "injected_adapter_fault"

    assert by_mode["deterministic_roles"]["success"] is True
    assert by_mode["deterministic_roles"]["goal_satisfied"] is True
    assert by_mode["deterministic_roles"]["attempts"] == 2

    lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 3
    assert summary["fixed"]["passed"] == 0
    assert summary["fixed"]["faults_triggered"] == 1
    assert summary["fixed"]["cost_known"] is True
    assert summary["deterministic"]["passed"] == 1
    assert summary["deterministic"]["faults_triggered"] == 1
    assert summary["deterministic_roles"]["passed"] == 1
    assert summary["deterministic_roles"]["faults_triggered"] == 1
    assert summary["deterministic_roles"]["total_http_requests"] == 0


def test_benchmark_compare_flushes_every_episode_before_later_crash_and_records_composite_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import benchmarks.compare as cmp_mod

    # 1. Even if episode #2 raises an unhandled exception outside run_single_episode, episode #1 is already on disk.
    out_crash = tmp_path / "crash_flush.jsonl"
    real_run = cmp_mod.run_single_episode
    call_idx = {"n": 0}

    def _boom_on_second(**kwargs: Any) -> dict[str, Any]:
        call_idx["n"] += 1
        if call_idx["n"] == 2:
            raise KeyboardInterrupt("simulated crash after first paid episode")
        return real_run(**kwargs)

    monkeypatch.setattr(cmp_mod, "run_single_episode", _boom_on_second)
    with pytest.raises(KeyboardInterrupt):
        cmp_mod.run_comparison_suite(
            seeds=[0, 1],
            modes=["deterministic"],
            backend="mock",
            out_jsonl=out_crash,
        )
    monkeypatch.undo()

    flushed_rows = [json.loads(line) for line in out_crash.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(flushed_rows) == 1
    assert flushed_rows[0]["seed"] == 0
    assert flushed_rows[0]["success"] is True

    # 2. Composite multi-cube command in matched suite records clean error for fixed/deterministic without aborting roles!
    out_comp = tmp_path / "composite.jsonl"
    rows, summary = run_comparison_suite(
        seeds=[0],
        modes=["fixed", "deterministic", "deterministic_roles"],
        instruction="Move red_cube_01 to left, then move blue_cube_01 to right",
        backend="mock",
        out_jsonl=out_comp,
    )
    by_mode = {r["mode"]: r for r in rows}
    assert by_mode["fixed"]["success"] is False
    assert by_mode["fixed"]["actions"] == 0
    assert by_mode["deterministic"]["success"] is False
    assert by_mode["deterministic_roles"]["success"] is True
    assert by_mode["deterministic_roles"]["goal_satisfied"] is True
    assert len(out_comp.read_text(encoding="utf-8").splitlines()) == 3


def test_benchmark_compare_counts_vlm_single_http_without_usage_and_marks_unknown_cost() -> None:
    from orchestrator.planners.vlm import VLMConfig, VLMPlanner

    seq = iter(
        [
            {"choices": [{"message": {"content": '{"type":"tool_call","tool":"pick","arguments":{"target":"red_cube_01"}}'}}]},  # no usage!
            TimeoutError("upstream timeout"),
        ]
    )

    def _transport(_u: str, _p: dict[str, Any], _h: dict[str, str], _t: float) -> dict[str, Any]:
        nxt = next(seq)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    planner = VLMPlanner(
        VLMConfig(base_url="https://routerai.ru/api/v1", model="google/gemini-3.1-flash-lite", frame_mode="none"),
        transport=_transport,
    )
    row = __import__("benchmarks.compare", fromlist=["run_single_episode"]).run_single_episode(
        mode="vlm_single",
        seed=0,
        instruction="Move red_cube_01 to left",
        backend="mock",
        planner_override=planner,
    )
    assert row["success"] is False
    assert row["reason"] == "vlm_transport_error"
    assert row["http_requests"] == 2
    assert row["cost_known"] is False
    assert row["cost_rub"] is None



@pytest.mark.mujoco
def test_benchmark_compare_mujoco_seed0_grasp_failure(tmp_path: Path) -> None:
    out_jsonl = tmp_path / "mujoco_compare.jsonl"
    code = compare_main(
        [
            "--instruction",
            "Move red_cube_01 to left",
            "--seeds",
            "0",
            "--modes",
            "fixed",
            "deterministic",
            "deterministic_roles",
            "--fault-mode",
            "grasp_failed",
            "--backend",
            "oracle",
            "--out",
            str(out_jsonl),
        ]
    )
    assert code == 0
    rows = {json.loads(line)["mode"]: json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()}
    assert rows["fixed"]["goal_satisfied"] is False
    assert rows["deterministic"]["goal_satisfied"] is True
    assert rows["deterministic_roles"]["goal_satisfied"] is True
