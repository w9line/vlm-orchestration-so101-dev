"""Matched-scene comparison runner: fixed plan vs single recovery vs six-role workflow."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal, Sequence

from orchestrator.contracts import (
    Decision,
    PINNED_ORACLE_BACKEND_SHA,
    RunLimits,
    RunResult,
    StepContext,
)
from orchestrator.failure_analysis import extract_goal_target_and_destination
from orchestrator.goal_resolver import resolve_goal_from_observation
from orchestrator.loop import run as run_single_loop
from orchestrator.planners.deterministic import DeterministicPlanner
from orchestrator.planners.vlm import FrameMode, VLMConfig, VLMPlanner
from orchestrator.roles import (
    DeterministicRoleDecider,
    RoleRoutingConfig,
    VLMRoleClient,
    WorkflowLimits,
)
from orchestrator.workflow import run_workflow

CompareMode = Literal["fixed", "deterministic", "deterministic_roles", "vlm_single", "vlm_roles"]
FaultMode = Literal["none", "grasp_failed", "object_lost"]
VALID_COMPARE_MODES: tuple[CompareMode, ...] = (
    "fixed",
    "deterministic",
    "deterministic_roles",
    "vlm_single",
    "vlm_roles",
)


class FixedPlanPlanner:
    """Non-adaptive baseline executing [pick(target), place(destination)] blindly without recovery."""

    mode: str = "fixed"

    def __init__(self) -> None:
        self._step_cursor = 0

    def choose(self, context: StepContext) -> Decision:
        target, destination = extract_goal_target_and_destination(context.goal)
        if target is None or destination is None:
            return Decision.stop("ambiguous_goal")
        idx = self._step_cursor
        self._step_cursor += 1
        if idx == 0:
            return Decision.tool_call("pick", {"target": target})
        if idx == 1:
            return Decision.tool_call("place", {"destination": destination})
        return Decision.stop("fixed_plan_exhausted")


def _build_backend_plugin(
    *,
    backend: Literal["oracle", "mock"],
    fault_mode: FaultMode,
    seed: int,
    scenario: str = "tabletop",
) -> tuple[Any, str, str | None]:
    if backend == "mock":
        from plugins.mock import MockOraclePlugin
        from plugins.oracle import (
            SyntheticFirstGraspFaultPlugin,
            SyntheticFirstPlaceObjectLostPlugin,
        )

        base: Any = MockOraclePlugin(seed=seed, enable_release=True)
        sha = "mock"
    else:
        from plugins.oracle import (
            OraclePluginAdapter,
            SyntheticFirstGraspFaultPlugin,
            SyntheticFirstPlaceObjectLostPlugin,
        )

        base = OraclePluginAdapter(seed=seed, scenario=scenario)
        sha = PINNED_ORACLE_BACKEND_SHA

    if fault_mode == "grasp_failed":
        return SyntheticFirstGraspFaultPlugin(base), sha, "injected_adapter_fault"
    if fault_mode == "object_lost":
        return SyntheticFirstPlaceObjectLostPlugin(base), sha, "injected_adapter_fault"
    return base, sha, None


def _classify_failure_domain(reason: str, success: bool) -> str | None:
    if success:
        return None
    if reason == "vlm_transport_error":
        return "network"
    if reason == "timeout_exceeded":
        return "timeout"
    if reason in {
        "invalid_arguments",
        "invalid_role_output",
        "unknown_tool",
        "invalid_state_precondition",
        "task_plan_mismatch",
        "stale_tool_plan",
        "false_success_blocked",
        "role_call_budget_exhausted",
        "planner_stopped",
    }:
        return "model"
    return "physical"


def _aggregate_http_stats(
    entries: list[dict[str, Any]],
    *,
    is_paid_vlm: bool,
) -> tuple[int, int, dict[str, int], float | None, bool, float]:
    """Count all HTTP attempts uniformly and distinguish unknown cost from confirmed 0.0."""
    http_requests = len(entries)
    repairs = sum(
        1
        for item in entries
        if bool(item.get("is_repair"))
        or int(item.get("attempt", 1)) > 1
        or int(item.get("format_repairs", 0)) > 0
    )
    tokens = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    partial_cost = 0.0
    known_cost_calls = 0

    for item in entries:
        u = item.get("usage") if isinstance(item, dict) else None
        if isinstance(u, dict):
            for k in tokens:
                if isinstance(u.get(k), int):
                    tokens[k] += int(u[k])
            raw_cost = u.get("cost")
            if isinstance(raw_cost, (int, float)) and not isinstance(raw_cost, bool) and math.isfinite(float(raw_cost)):
                partial_cost += float(raw_cost)
                known_cost_calls += 1

    if not is_paid_vlm:
        return 0, 0, tokens, 0.0, True, 0.0

    reported_cost = round(partial_cost, 6)
    if http_requests > 0 and known_cost_calls == http_requests:
        return http_requests, repairs, tokens, reported_cost, True, reported_cost
    return http_requests, repairs, tokens, None, False, reported_cost


def _count_deterministic_roles(events: tuple[dict[str, Any], ...]) -> int:
    return sum(1 for ev in events if ev.get("event_type") == "role_decision")


_PHYSICAL_EXECUTION_ERROR_CODES = frozenset(
    {
        "GRASP_FAILED",
        "OBJECT_LOST",
        "PLACEMENT_FAILED",
        "UNSTABLE_PLACEMENT",
        "RELEASE_FAILED",
        "TARGET_UNREACHABLE",
        "GRIPPER_OCCUPIED",
        "GRIPPER_EMPTY",
        "NO_FREE_SPACE",
        "OBJECT_NOT_FOUND",
        "AMBIGUOUS_TARGET",
    }
)


def _extract_fault_signals(
    events: tuple[dict[str, Any], ...],
    fault_mode: FaultMode,
) -> tuple[bool, bool, list[str], list[str], list[str]]:
    """Distinguish scheduled synthetic faults from natural execution failures (excluding network/model step errors)."""
    all_codes: list[str] = []
    injected_codes: list[str] = []
    natural_execution_codes: list[str] = []

    for ev in events:
        if ev.get("event_type") == "step" and isinstance(ev.get("error"), dict):
            err = ev["error"]
            code = err.get("code")
            if not isinstance(code, str) or not code:
                continue
            all_codes.append(code)
            details = err.get("details")
            is_injected = (
                isinstance(details, dict)
                and details.get("synthetic_interface_fault") is True
                and details.get("fault_source") == "injected_adapter_fault"
            )
            if is_injected:
                injected_codes.append(code)
            elif code in _PHYSICAL_EXECUTION_ERROR_CODES:
                natural_execution_codes.append(code)

    target_code = {"grasp_failed": "GRASP_FAILED", "object_lost": "OBJECT_LOST"}.get(fault_mode)
    target_triggered = bool(target_code and target_code in injected_codes)
    natural_triggered = bool(natural_execution_codes)
    return target_triggered, natural_triggered, all_codes, injected_codes, natural_execution_codes


def _default_model_label(mode: CompareMode) -> str:
    return {
        "fixed": "fixed_plan",
        "deterministic": "deterministic",
        "deterministic_roles": "deterministic_roles",
        "vlm_single": "vlm_single",
        "vlm_roles": "vlm_roles",
    }[mode]


def run_single_episode(
    *,
    mode: CompareMode,
    seed: int,
    instruction: str,
    fault_mode: FaultMode = "none",
    backend: Literal["oracle", "mock"] = "oracle",
    scenario: str = "tabletop",
    max_actions: int = 8,
    max_pick_attempts: int = 2,
    timeout_s: float = 120.0,
    vlm_profile: Literal["routerai", "mtr", "local_qwen"] = "routerai",
    vlm_frame_mode: FrameMode = "front",
    role_config_path: Path | None = None,
    trace_dir: Path | None = None,
    planner_override: Any | None = None,
    decider_override: Any | None = None,
) -> dict[str, Any]:
    """Run one matched episode in a fresh backend instance; never raises to preserve prior rows."""
    t0 = time.monotonic()
    plugin = None
    backend_sha = "unknown"
    fault_source: str | None = None
    model_name = _default_model_label(mode)
    trace_path = (trace_dir / f"seed{seed}_{fault_mode}_{mode}.jsonl") if trace_dir is not None else None

    planner: Any = None
    decider: Any = None
    limits_dict: dict[str, Any] = {"max_actions": max_actions, "max_pick_attempts": max_pick_attempts, "timeout_s": timeout_s}

    try:
        plugin, backend_sha, fault_source = _build_backend_plugin(
            backend=backend,
            fault_mode=fault_mode,
            seed=seed,
            scenario=scenario,
        )

        if mode in {"fixed", "deterministic", "vlm_single"}:
            limits = RunLimits(
                max_actions=max_actions,
                max_pick_attempts=max_pick_attempts,
                timeout_s=timeout_s,
            )
            limits_dict = asdict(limits)
            obs_res = plugin.invoke_tool("observe", {})
            if not obs_res.success or not isinstance(obs_res.output, dict):
                raise RuntimeError("backend_unavailable")
            res_goal = resolve_goal_from_observation(instruction, obs_res.output, scenario=scenario)
            if res_goal.goal is None:
                raise ValueError(f"goal_resolution_failed:{res_goal.reason or 'ambiguous_goal'}")

            if planner_override is not None:
                planner = planner_override
                model_name = getattr(planner, "config", None).model if hasattr(planner, "config") else getattr(planner, "mode", model_name)
            elif mode == "fixed":
                planner = FixedPlanPlanner()
                model_name = "fixed_plan"
            elif mode == "deterministic":
                planner = DeterministicPlanner()
                model_name = "deterministic"
            else:
                cfg = VLMConfig.from_env(profile=vlm_profile, frame_mode=vlm_frame_mode, timeout_s=min(60.0, timeout_s))
                model_name = cfg.model

                def _fetch_frame(camera: str) -> dict[str, Any] | None:
                    r = plugin.invoke_tool("get_frame", {"camera": camera})
                    return r.output if r.success else None

                planner = VLMPlanner(cfg, frame_provider=_fetch_frame if vlm_frame_mode != "none" else None)

            result: RunResult = run_single_loop(
                goal=res_goal.goal,
                planner=planner,
                plugin=plugin,
                limits=limits,
                seed=seed,
                scenario=scenario,
                backend_sha=backend_sha,
                fault_source=fault_source,
                trace_path=trace_path,
            )
            if isinstance(planner, VLMPlanner):
                http_requests, format_repairs, tokens, cost_rub, cost_known, reported_cost = _aggregate_http_stats(
                    planner.call_history,
                    is_paid_vlm=True,
                )
            else:
                http_requests, format_repairs, tokens, cost_rub, cost_known, reported_cost = (
                    0,
                    0,
                    {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                    0.0,
                    True,
                    0.0,
                )
            role_calls = 0
        else:
            wf_limits = WorkflowLimits(
                max_actions=max_actions,
                max_pick_attempts_per_goal=max_pick_attempts,
                timeout_s=timeout_s,
            )
            limits_dict = asdict(wf_limits)
            if decider_override is not None:
                decider = decider_override
                model_name = getattr(decider, "mode", model_name)
            elif mode == "deterministic_roles":
                decider = DeterministicRoleDecider()
                model_name = "deterministic_roles"
            else:
                routing = RoleRoutingConfig.from_env(
                    profile=vlm_profile,
                    config_path=role_config_path,
                    timeout_s=min(60.0, timeout_s),
                )
                model_name = routing.for_role("decompose").model

                def _fetch_role_frame(camera: str) -> dict[str, Any] | None:
                    r = plugin.invoke_tool("get_frame", {"camera": camera})
                    return r.output if r.success else None

                decider = VLMRoleClient(routing, frame_provider=_fetch_role_frame)

            result = run_workflow(
                instruction=instruction,
                decider=decider,
                plugin=plugin,
                limits=wf_limits,
                seed=seed,
                scenario=scenario,
                backend_sha=backend_sha,
                fault_source=fault_source,
                trace_path=trace_path,
            )
            if isinstance(decider, VLMRoleClient):
                http_requests, format_repairs, tokens, cost_rub, cost_known, reported_cost = _aggregate_http_stats(
                    decider.call_history,
                    is_paid_vlm=True,
                )
                role_calls = http_requests
            else:
                role_calls = _count_deterministic_roles(result.events)
                http_requests, format_repairs, tokens, cost_rub, cost_known, reported_cost = (
                    0,
                    0,
                    {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                    0.0,
                    True,
                    0.0,
                )

        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
        fv = result.final_verify or {}
        goal_satisfied = bool(fv.get("goal_satisfied", False))
        fault_triggered, natural_fault_triggered, observed_errors, injected_errors, natural_errors = (
            _extract_fault_signals(result.events, fault_mode)
        )
        return {
            "mode": mode,
            "planner_mode": result.planner_mode,
            "model": model_name,
            "backend_sha": backend_sha,
            "seed": seed,
            "scenario": scenario,
            "fault_mode": fault_mode,
            "fault_source": fault_source,
            "fault_triggered": fault_triggered,
            "natural_fault_triggered": natural_fault_triggered,
            "observed_errors": observed_errors,
            "injected_errors": injected_errors,
            "natural_errors": natural_errors,
            "recovered_after_target_fault": bool(fault_triggered and result.success and goal_satisfied),
            "limits": limits_dict,
            "success": result.success,
            "reason": result.reason,
            "failure_domain": _classify_failure_domain(result.reason, result.success),
            "goal_satisfied": goal_satisfied,
            "gripper_released": bool(fv.get("gripper_released", False)),
            "verify_status": fv.get("status", "unknown"),
            "actions": result.steps_executed,
            "attempts": result.pick_attempts,
            "role_calls": role_calls,
            "http_requests": http_requests,
            "format_repairs": format_repairs,
            "elapsed_ms": elapsed_ms,
            "usage": tokens,
            "cost_rub": cost_rub,
            "cost_known": cost_known,
            "reported_cost_rub": reported_cost,
            "trace_path": str(trace_path) if trace_path is not None else None,
        }
    except Exception as exc:  # noqa: BLE001
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
        msg = str(exc)
        if msg.startswith("goal_resolution_failed:"):
            reason = msg.split(":", 1)[1] or "ambiguous_goal"
        elif msg == "backend_unavailable":
            reason = "backend_unavailable"
        else:
            reason = f"episode_error_{type(exc).__name__}"

        # Preserve any HTTP attempts that already occurred before the failure!
        if isinstance(planner, VLMPlanner):
            http_requests, format_repairs, tokens, cost_rub, cost_known, reported_cost = _aggregate_http_stats(
                planner.call_history,
                is_paid_vlm=True,
            )
            role_calls = 0
        elif isinstance(decider, VLMRoleClient):
            http_requests, format_repairs, tokens, cost_rub, cost_known, reported_cost = _aggregate_http_stats(
                decider.call_history,
                is_paid_vlm=True,
            )
            role_calls = http_requests
        else:
            is_paid = mode in {"vlm_single", "vlm_roles"}
            http_requests, format_repairs, tokens, cost_rub, cost_known, reported_cost = (
                0,
                0,
                {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                (None if is_paid else 0.0),
                (not is_paid),
                0.0,
            )
            role_calls = 0

        return {
            "mode": mode,
            "planner_mode": mode,
            "model": model_name,
            "backend_sha": backend_sha,
            "seed": seed,
            "scenario": scenario,
            "fault_mode": fault_mode,
            "fault_source": fault_source,
            "fault_triggered": False,
            "natural_fault_triggered": False,
            "observed_errors": [],
            "injected_errors": [],
            "natural_errors": [],
            "recovered_after_target_fault": False,
            "limits": limits_dict,
            "success": False,
            "reason": reason,
            "failure_domain": "model" if reason in {"ambiguous_goal", "unsupported_goal", "target_not_found"} else "physical",
            "goal_satisfied": False,
            "gripper_released": False,
            "verify_status": "unknown",
            "actions": 0,
            "attempts": 0,
            "role_calls": role_calls,
            "http_requests": http_requests,
            "format_repairs": format_repairs,
            "elapsed_ms": elapsed_ms,
            "usage": tokens,
            "cost_rub": cost_rub,
            "cost_known": cost_known,
            "reported_cost_rub": reported_cost,
            "trace_path": str(trace_path) if trace_path is not None else None,
        }
    finally:
        if plugin is not None:
            try:
                plugin.close()
            except Exception:  # noqa: BLE001
                pass


def summarize_results(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregate per-mode pass rate, fault activation, latency median/mean, requests, and cost."""
    by_mode: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_mode.setdefault(row["mode"], []).append(row)

    summary: dict[str, dict[str, Any]] = {}
    for mode, items in by_mode.items():
        latencies = [float(x["elapsed_ms"]) for x in items]
        passed = sum(1 for x in items if x["success"] and x["goal_satisfied"])
        unknown_cost_eps = sum(1 for x in items if not x.get("cost_known", False))
        known_costs = [float(x["cost_rub"]) for x in items if x.get("cost_known") and x.get("cost_rub") is not None]
        partial_costs = [float(x.get("reported_cost_rub", 0.0)) for x in items]
        faults_triggered = sum(1 for x in items if x.get("fault_triggered"))
        passed_after_fault = sum(
            1 for x in items if x.get("fault_triggered") and x.get("success") and x.get("goal_satisfied")
        )
        network_failures = sum(1 for x in items if x.get("failure_domain") == "network")
        timeout_failures = sum(1 for x in items if x.get("failure_domain") == "timeout")
        non_network_episodes = len(items) - network_failures
        summary[mode] = {
            "total": len(items),
            "scheduled": len(items),
            "passed": passed,
            "pass_rate": round(passed / len(items), 4) if items else 0.0,
            "faults_triggered": faults_triggered,
            "passed_after_target_fault": passed_after_fault,
            "non_network_episodes": non_network_episodes,
            "passed_after_target_fault_excluding_network_rate": (
                round(passed_after_fault / non_network_episodes, 4) if non_network_episodes else 0.0
            ),
            "no_target_fault_episodes": len(items) - faults_triggered,
            "natural_fault_episodes": sum(1 for x in items if x.get("natural_fault_triggered")),
            "technical_retries": sum(int(x.get("format_repairs", 0)) for x in items),
            "network_failures": network_failures,
            "timeout_failures": timeout_failures,
            "model_failures": sum(1 for x in items if x.get("failure_domain") == "model"),
            "physical_failures": sum(1 for x in items if x.get("failure_domain") == "physical"),
            "avg_elapsed_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
            "p50_elapsed_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
            "total_http_requests": sum(int(x["http_requests"]) for x in items),
            "total_cost_rub": round(sum(known_costs), 6) if unknown_cost_eps == 0 else None,
            "cost_known": unknown_cost_eps == 0,
            "reported_cost_rub": round(sum(partial_costs), 6),
            "unknown_cost_episodes": unknown_cost_eps,
        }
    return summary


def run_comparison_suite(
    *,
    seeds: Sequence[int],
    modes: Sequence[CompareMode],
    instruction: str = "Move red_cube_01 to left",
    fault_mode: FaultMode = "none",
    backend: Literal["oracle", "mock"] = "oracle",
    max_actions: int = 8,
    max_pick_attempts: int = 2,
    timeout_s: float = 120.0,
    vlm_profile: Literal["routerai", "mtr", "local_qwen"] = "routerai",
    vlm_frame_mode: FrameMode = "front",
    role_config_path: Path | None = None,
    out_jsonl: Path | None = None,
    summary_out: Path | None = None,
    trace_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Run matched comparison across seeds & modes, flushing every completed episode immediately to JSONL."""
    rows: list[dict[str, Any]] = []
    fh = None
    try:
        if out_jsonl is not None:
            out_jsonl.parent.mkdir(parents=True, exist_ok=True)
            fh = out_jsonl.open("w", encoding="utf-8", newline="\n")

        for seed in seeds:
            for mode in modes:
                row = run_single_episode(
                    mode=mode,
                    seed=seed,
                    instruction=instruction,
                    fault_mode=fault_mode,
                    backend=backend,
                    max_actions=max_actions,
                    max_pick_attempts=max_pick_attempts,
                    timeout_s=timeout_s,
                    vlm_profile=vlm_profile,
                    vlm_frame_mode=vlm_frame_mode,
                    role_config_path=role_config_path,
                    trace_dir=trace_dir,
                )
                rows.append(row)
                if fh is not None:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
    finally:
        if fh is not None:
            fh.close()

    summary = summarize_results(rows)
    if summary_out is not None:
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        summary_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return rows, summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare orchestrator modes on matched scenes.")
    parser.add_argument("--instruction", default="Move red_cube_01 to left")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--modes", nargs="+", choices=VALID_COMPARE_MODES, default=["fixed", "deterministic", "deterministic_roles"])
    parser.add_argument("--fault-mode", choices=("none", "grasp_failed", "object_lost"), default="none")
    parser.add_argument("--backend", choices=("oracle", "mock"), default="oracle")
    parser.add_argument("--max-actions", type=int, default=8)
    parser.add_argument("--max-pick-attempts", type=int, default=2)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--vlm-profile", choices=("routerai", "mtr", "local_qwen"), default="routerai")
    parser.add_argument("--vlm-frame-mode", choices=("none", "front", "wrist"), default="front")
    parser.add_argument("--role-config", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--summary-out", type=Path, default=None)
    parser.add_argument("--trace-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    rows, summary = run_comparison_suite(
        seeds=args.seeds,
        modes=args.modes,
        instruction=args.instruction,
        fault_mode=args.fault_mode,
        backend=args.backend,
        max_actions=args.max_actions,
        max_pick_attempts=args.max_pick_attempts,
        timeout_s=args.timeout_s,
        vlm_profile=args.vlm_profile,
        vlm_frame_mode=args.vlm_frame_mode,
        role_config_path=args.role_config,
        out_jsonl=args.out,
        summary_out=args.summary_out,
        trace_dir=args.trace_dir,
    )
    print(json.dumps({"rows": rows, "summary": summary}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
