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
    assert summary["deterministic"]["passed"] == 1
    assert summary["deterministic_roles"]["passed"] == 1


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
