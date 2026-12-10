"""Offline unit tests for controlled `step_verify` A/B model comparison harness."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from benchmarks.step_verify_eval import (
    capture_default_cases,
    evaluate_step_verify_models,
)
from orchestrator.roles import RoleRoutingConfig


def test_step_verify_eval_measures_first_attempt_accuracy_and_diagnostics_identically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ROUTERAI_API_KEY", "test-key")
    cases = capture_default_cases(backend="mock", retry_seeds=(5,))
    assert [c.category for c in cases] == [
        "empty_after_grasp_failed",
        "unclear_or_contradictory",
        "holding_after_retry_pick",
    ]

    sent_payloads_by_model: dict[str, list[dict[str, Any]]] = {}

    def _transport(_url: str, payload: dict[str, Any], _headers: dict[str, str], _timeout: float) -> dict[str, Any]:
        model = payload["model"]
        sent_payloads_by_model.setdefault(model, []).append(payload)
        user_msg = json.loads(payload["messages"][1]["content"][0]["text"])
        plugin_ok = bool(user_msg["plugin_result"]["success"])
        held = user_msg["state_after"].get("held_object_id")

        if model == "weak-model":
            # Case 1 (empty_after_grasp_failed): fails format on attempt 1 (length), succeeds on attempt 2.
            if not plugin_ok:
                if "format_repair_error" not in user_msg:
                    return {"choices": [{"finish_reason": "length", "message": {"content": '{"status":"failed","evidence":["cut'}}]}
                return {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": json.dumps(
                                    {
                                        "status": "failed",
                                        "reason_code": "grasp_failed",
                                        "evidence": ["repaired_empty_gripper"],
                                        "state_matches_expected": False,
                                    }
                                )
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 55, "completion_tokens": 12, "total_tokens": 67, "cost": 0.01},
                }
            # Case 2 (unclear): hallucinates passed=True despite empty gripper -> valid JSON but wrong accuracy!
            if plugin_ok and held is None:
                return {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": json.dumps(
                                    {
                                        "status": "passed",
                                        "reason_code": "guessed_ok",
                                        "evidence": ["assumed_pick_worked"],
                                        "state_matches_expected": True,
                                    }
                                )
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60, "cost": 0.01},
                }
            # Case 3 (holding): fails schema twice -> invalid_after_repair.
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                {
                                    "status": "passed",
                                    "reason_code": "Bad Code",
                                    "evidence": ["ok"],
                                    "state_matches_expected": True,
                                }
                            )
                        },
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60, "cost": 0.01},
            }

        # Strong model: valid 1st attempt on all 3 and accurate assessments.
        if not plugin_ok:
            out = {"status": "failed", "reason_code": "grasp_failed", "evidence": ["empty_gripper"], "state_matches_expected": False}
        elif held is None:
            out = {"status": "uncertain", "reason_code": "visual_state_contradiction", "evidence": ["no_cube_held"], "state_matches_expected": False}
        else:
            out = {"status": "passed", "reason_code": "holding_confirmed", "evidence": ["red_cube_held"], "state_matches_expected": True}
        return {
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(out)}}],
            "usage": {"prompt_tokens": 60, "completion_tokens": 15, "total_tokens": 75, "cost": 0.03},
        }

    out_jsonl = tmp_path / "sv_eval.jsonl"
    summary_json = tmp_path / "sv_summary.json"
    rows, summary = evaluate_step_verify_models(
        cases=cases,
        models=["weak-model", "strong-model"],
        routing_factory=lambda m: RoleRoutingConfig.from_env(profile="routerai").with_override("step_verify", model=m),
        transport=_transport,
        max_format_repairs=1,
        out_jsonl=out_jsonl,
        summary_out=summary_json,
    )
    assert len(rows) == 6
    assert out_jsonl.exists() and summary_json.exists()

    weak = summary["weak-model"]
    assert weak["total_cases"] == 3
    assert weak["first_attempt_valid"] == 1
    assert weak["repaired_valid"] == 2
    assert weak["assessment_correct"] == 1
    assert weak["format_repair_count"] == 2  # 1 successful repair + 1 failed repair attempt
    assert weak["invalid_output_count"] == 1
    assert any(d["error_code"] == "json_decode_error" and d["finish_reason"] == "length" for d in weak["failure_diagnostics"])
    assert any(d["error_code"] == "invalid_code_format" and d["schema_field"] == "StepAssessment.reason_code" for d in weak["failure_diagnostics"])

    strong = summary["strong-model"]
    assert strong["first_attempt_valid"] == 3
    assert strong["repaired_valid"] == 3
    assert strong["assessment_correct"] == 3
    assert strong["total_cost_rub"] == 0.09
    assert strong["failure_diagnostics"] == []
