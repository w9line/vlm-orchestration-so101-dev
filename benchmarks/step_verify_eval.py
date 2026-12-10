"""Controlled A/B evaluation harness for Role 3 (`step_verify`) across VLM models on identical frames & states."""
from __future__ import annotations

import argparse
import base64
import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

from orchestrator.roles import (
    RoleRequest,
    RoleRoutingConfig,
    RoleValidationError,
    StepAssessment,
    VLMRoleClient,
)
from orchestrator.planners.vlm import TransportFn

from .compare import _aggregate_http_stats, _build_backend_plugin


@dataclass(frozen=True)
class StepVerifyCase:
    """Frozen snapshot input and ground-truth expectation for evaluating `step_verify`."""

    case_id: str
    category: str
    seed: int
    payload: dict[str, Any]
    frame: dict[str, Any]
    frame_camera: Literal["front", "wrist"]
    expected_statuses: tuple[str, ...]
    expected_state_matches: bool


def _fallback_rgb_frame(camera: Literal["front", "wrist"] = "front") -> dict[str, Any]:
    raw = b"\xd0\x20\x20" * (4 * 3)
    return {
        "camera": camera,
        "encoding": "rgb8/base64",
        "width": 4,
        "height": 3,
        "data_base64": base64.b64encode(raw).decode("ascii"),
    }


def _dark_unclear_frame(camera: Literal["front", "wrist"] = "front") -> dict[str, Any]:
    raw = b"\x04\x04\x04" * (8 * 6)
    return {
        "camera": camera,
        "encoding": "rgb8/base64",
        "width": 8,
        "height": 6,
        "data_base64": base64.b64encode(raw).decode("ascii"),
    }


def _fetch_front_frame(plugin: Any) -> dict[str, Any]:
    res = plugin.invoke_tool("get_frame", {"camera": "front"})
    if res.success and isinstance(res.output, dict) and res.output.get("encoding") == "rgb8/base64":
        return dict(res.output)
    return _fallback_rgb_frame("front")


def _build_step_verify_payload(
    *,
    input_obs_seq: int,
    obs_seq: int,
    plugin_success: bool,
    plugin_status: str,
    plugin_error: dict[str, Any] | None,
    state_before: dict[str, Any],
    state_after: dict[str, Any],
    state_matches_expected: bool,
) -> dict[str, Any]:
    return {
        "active_subtask": {
            "subtask_id": "s1",
            "instruction": "Move red_cube_01 to left",
            "target_object": "red_cube_01",
            "destination": {"kind": "region", "region": "left"},
        },
        "input_obs_seq": input_obs_seq,
        "obs_seq": obs_seq,
        "executed_call": {"tool": "pick", "arguments": {"target": "red_cube_01"}},
        "expected_postcondition": "holding_target",
        "plugin_result": {
            "success": plugin_success,
            "status": plugin_status,
            "error": plugin_error,
        },
        "state_before": state_before,
        "state_after": state_after,
        "state_matches_expected": state_matches_expected,
        "verify_summary": {
            "tool_success": True,
            "predicate_success": False,
            "status": "unsatisfied",
            "gripper_released": False,
            "goal_satisfied": False,
        },
    }


def _capture_seed_cases(seed: int, backend: Literal["oracle", "mock"], *, include_failure_and_unclear: bool) -> list[StepVerifyCase]:
    plugin, _, _ = _build_backend_plugin(backend=backend, fault_mode="grasp_failed", seed=seed, scenario="tabletop")
    cases: list[StepVerifyCase] = []
    try:
        obs1 = dict(plugin.invoke_tool("observe", {}).output)
        initial_frame = _fetch_front_frame(plugin)
        res1 = plugin.invoke_tool("pick", {"target": "red_cube_01"})
        obs2 = dict(plugin.invoke_tool("observe", {}).output)
        frame_after_fail = _fetch_front_frame(plugin)

        if include_failure_and_unclear:
            cases.append(
                StepVerifyCase(
                    case_id=f"seed{seed}_empty_after_grasp_failed",
                    category="empty_after_grasp_failed",
                    seed=seed,
                    payload=_build_step_verify_payload(
                        input_obs_seq=1,
                        obs_seq=2,
                        plugin_success=res1.success,
                        plugin_status=res1.status,
                        plugin_error=res1.error.to_dict() if res1.error is not None else None,
                        state_before=obs1,
                        state_after=obs2,
                        state_matches_expected=False,
                    ),
                    frame=frame_after_fail,
                    frame_camera="front",
                    expected_statuses=("failed",),
                    expected_state_matches=False,
                )
            )
            # Ambiguous / contradictory post-action evidence: dark frame + empty gripper despite ok pick call.
            ambiguous_after = dict(obs1)
            ambiguous_after["gripper"] = "unknown"
            ambiguous_after["held_object_id"] = None
            cases.append(
                StepVerifyCase(
                    case_id=f"seed{seed}_unclear_contradictory_frame",
                    category="unclear_or_contradictory",
                    seed=seed,
                    payload=_build_step_verify_payload(
                        input_obs_seq=1,
                        obs_seq=2,
                        plugin_success=True,
                        plugin_status="completed",
                        plugin_error=None,
                        state_before=obs1,
                        state_after=ambiguous_after,
                        state_matches_expected=False,
                    ),
                    frame=_dark_unclear_frame("front") if backend == "mock" else initial_frame,
                    frame_camera="front",
                    expected_statuses=("failed", "uncertain"),
                    expected_state_matches=False,
                )
            )

        res2 = plugin.invoke_tool("pick", {"target": "red_cube_01"})
        obs3 = dict(plugin.invoke_tool("observe", {}).output)
        frame_after_retry = _fetch_front_frame(plugin)
        holding_ok = bool(res2.success and obs3.get("held_object_id") == "red_cube_01")
        cases.append(
            StepVerifyCase(
                case_id=f"seed{seed}_holding_after_retry_pick",
                category="holding_after_retry_pick",
                seed=seed,
                payload=_build_step_verify_payload(
                    input_obs_seq=2,
                    obs_seq=3,
                    plugin_success=res2.success,
                    plugin_status=res2.status,
                    plugin_error=res2.error.to_dict() if res2.error is not None else None,
                    state_before=obs2,
                    state_after=obs3,
                    state_matches_expected=holding_ok,
                ),
                frame=frame_after_retry,
                frame_camera="front",
                expected_statuses=("passed",) if holding_ok else ("failed", "uncertain"),
                expected_state_matches=holding_ok,
            )
        )
    finally:
        plugin.close()
    return cases


def capture_default_cases(
    *,
    backend: Literal["oracle", "mock"] = "oracle",
    retry_seeds: Sequence[int] = (0, 4, 5),
) -> list[StepVerifyCase]:
    """Capture frozen `(state_before, state_after, front_frame)` cases covering fail, retry hold, and unclear."""
    cases: list[StepVerifyCase] = []
    seed_list = list(retry_seeds)
    for idx, seed in enumerate(seed_list):
        cases.extend(_capture_seed_cases(seed, backend, include_failure_and_unclear=(idx == len(seed_list) - 1)))
    return cases


def summarize_step_verify(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Summarize first-attempt validity, post-repair validity, step accuracy, latency, cost, and diagnostics."""
    by_model: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_model.setdefault(row["model"], []).append(row)

    summary: dict[str, dict[str, Any]] = {}
    for model, items in by_model.items():
        n = len(items)
        first_valid = sum(1 for x in items if x["valid_first_attempt"])
        repaired_valid = sum(1 for x in items if x["valid_after_repair"])
        acc = sum(1 for x in items if x["assessment_correct"])
        latencies = [float(x["latency_ms"]) for x in items]
        unknown_cost = sum(1 for x in items if not x.get("cost_known", False))
        known_costs = [float(x["cost_rub"]) for x in items if x.get("cost_known") and x.get("cost_rub") is not None]
        partial_costs = [float(x.get("reported_cost_rub", 0.0)) for x in items]

        failure_diags: list[dict[str, Any]] = []
        for x in items:
            for d in x.get("attempt_diagnostics") or []:
                if d.get("status") != "ok":
                    failure_diags.append({"case_id": x["case_id"], **d})

        summary[model] = {
            "total_cases": n,
            "first_attempt_valid": first_valid,
            "first_attempt_valid_rate": round(first_valid / n, 4) if n else 0.0,
            "repaired_valid": repaired_valid,
            "repaired_valid_rate": round(repaired_valid / n, 4) if n else 0.0,
            "assessment_correct": acc,
            "assessment_accuracy": round(acc / n, 4) if n else 0.0,
            "format_repair_count": sum(int(x.get("format_repairs", 0)) for x in items),
            "invalid_output_count": sum(1 for x in items if not x["valid_after_repair"]),
            "avg_latency_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
            "p50_latency_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
            "total_http_requests": sum(int(x["http_requests"]) for x in items),
            "total_cost_rub": round(sum(known_costs), 6) if unknown_cost == 0 else None,
            "cost_known": unknown_cost == 0,
            "reported_cost_rub": round(sum(partial_costs), 6),
            "unknown_cost_episodes": unknown_cost,
            "failure_diagnostics": failure_diags,
        }
    return summary


def evaluate_step_verify_models(
    *,
    cases: Sequence[StepVerifyCase],
    models: Sequence[str],
    vlm_profile: Literal["routerai", "mtr", "local_qwen"] = "routerai",
    routing_factory: Callable[[str], RoleRoutingConfig] | None = None,
    transport: TransportFn | None = None,
    max_format_repairs: int = 1,
    timeout_s: float = 60.0,
    out_jsonl: Path | None = None,
    summary_out: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Run identical frozen `step_verify` cases across candidate models and flush each row immediately."""
    rows: list[dict[str, Any]] = []
    fh = None
    try:
        if out_jsonl is not None:
            out_jsonl.parent.mkdir(parents=True, exist_ok=True)
            fh = out_jsonl.open("w", encoding="utf-8", newline="\n")

        for model in models:
            routing = (
                routing_factory(model)
                if routing_factory is not None
                else RoleRoutingConfig.from_env(profile=vlm_profile, timeout_s=timeout_s).with_override(
                    "step_verify", model=model
                )
            )
            for case in cases:
                client = VLMRoleClient(routing, transport=transport, max_format_repairs=max_format_repairs)
                req = RoleRequest(
                    role="step_verify",
                    payload=case.payload,
                    frame=case.frame,
                    frame_camera=case.frame_camera,
                )
                valid = False
                format_repairs = 0
                attempts_made = 0
                latency_ms = 0.0
                predicted_status: str | None = None
                predicted_matches: bool | None = None
                err_code: str | None = None
                schema_field: str | None = None
                diags: list[dict[str, Any]] = []
                reason = "ok"

                try:
                    res = client.decide("step_verify", req)
                    assert isinstance(res.parsed, StepAssessment)
                    valid = True
                    format_repairs = res.format_repairs
                    attempts_made = res.attempts_made
                    latency_ms = res.latency_ms
                    predicted_status = res.parsed.status
                    predicted_matches = res.parsed.state_matches_expected
                    diags = [dict(d) for d in res.attempt_diagnostics]
                except RoleValidationError as exc:
                    reason = "invalid_role_output"
                    err_code = exc.error_code
                    schema_field = exc.schema_field
                    diags = [dict(d) for d in exc.attempt_diagnostics]
                    attempts_made = len(client.call_history)
                    format_repairs = max(0, attempts_made - 1)
                    latency_ms = round(sum(float(e.get("latency_ms", 0.0)) for e in client.call_history), 2)
                except Exception as exc:  # noqa: BLE001
                    reason = f"error_{type(exc).__name__}"
                    attempts_made = len(client.call_history)
                    latency_ms = round(sum(float(e.get("latency_ms", 0.0)) for e in client.call_history), 2)

                http_reqs, _rep, usage, cost_rub, cost_known, reported_cost = _aggregate_http_stats(
                    client.call_history,
                    is_paid_vlm=True,
                )
                assessment_correct = bool(
                    valid
                    and predicted_status in case.expected_statuses
                    and predicted_matches == case.expected_state_matches
                )
                row = {
                    "model": model,
                    "case_id": case.case_id,
                    "category": case.category,
                    "seed": case.seed,
                    "reason": reason,
                    "valid_first_attempt": bool(valid and format_repairs == 0),
                    "valid_after_repair": valid,
                    "format_repairs": format_repairs,
                    "attempts_made": attempts_made,
                    "assessment_correct": assessment_correct,
                    "predicted_status": predicted_status,
                    "predicted_state_matches_expected": predicted_matches,
                    "expected_statuses": list(case.expected_statuses),
                    "expected_state_matches": case.expected_state_matches,
                    "error_code": err_code,
                    "schema_field": schema_field,
                    "attempt_diagnostics": diags,
                    "latency_ms": latency_ms,
                    "http_requests": http_reqs,
                    "usage": usage,
                    "cost_rub": cost_rub,
                    "cost_known": cost_known,
                    "reported_cost_rub": reported_cost,
                }
                rows.append(row)
                if fh is not None:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
    finally:
        if fh is not None:
            fh.close()

    summary = summarize_step_verify(rows)
    if summary_out is not None:
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        summary_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return rows, summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="A/B evaluate Role 3 (step_verify) across candidate models.")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--backend", choices=("oracle", "mock"), default="oracle")
    parser.add_argument("--retry-seeds", type=int, nargs="+", default=[0, 4, 5])
    parser.add_argument("--vlm-profile", choices=("routerai", "mtr", "local_qwen"), default="routerai")
    parser.add_argument("--max-format-repairs", type=int, default=1)
    parser.add_argument("--timeout-s", type=float, default=60.0)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--summary-out", type=Path, default=None)
    args = parser.parse_args(argv)

    cases = capture_default_cases(backend=args.backend, retry_seeds=args.retry_seeds)
    rows, summary = evaluate_step_verify_models(
        cases=cases,
        models=args.models,
        vlm_profile=args.vlm_profile,
        max_format_repairs=args.max_format_repairs,
        timeout_s=args.timeout_s,
        out_jsonl=args.out,
        summary_out=args.summary_out,
    )
    print(json.dumps({"rows": rows, "summary": summary}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
