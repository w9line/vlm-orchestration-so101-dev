"""Matched-scene comparison runner: fixed plan vs single recovery vs six-role workflow."""
from __future__ import annotations

import argparse
import json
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
from orchestrator.planners.vlm import DEFAULT_ROUTERAI_MODEL, FrameMode, VLMConfig, VLMPlanner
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

        plugin = MockOraclePlugin(
            seed=seed,
            fail_pick_attempts={1} if fault_mode == "grasp_failed" else None,
            fail_place_object_lost_attempts={1} if fault_mode == "object_lost" else None,
            enable_release=True,
        )
        return plugin, "mock", ("injected_adapter_fault" if fault_mode != "none" else None)

    from plugins.oracle import (
        OraclePluginAdapter,
        SyntheticFirstGraspFaultPlugin,
        SyntheticFirstPlaceObjectLostPlugin,
    )

    base = OraclePluginAdapter(seed=seed, scenario=scenario)
    if fault_mode == "grasp_failed":
        return SyntheticFirstGraspFaultPlugin(base), PINNED_ORACLE_BACKEND_SHA, "injected_adapter_fault"
    if fault_mode == "object_lost":
        return SyntheticFirstPlaceObjectLostPlugin(base), PINNED_ORACLE_BACKEND_SHA, "injected_adapter_fault"
    return base, PINNED_ORACLE_BACKEND_SHA, None


def _classify_failure_domain(reason: str, success: bool) -> str | None:
    if success:
        return None
    if reason in {"vlm_transport_error", "timeout_exceeded"}:
        return "network"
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


def _aggregate_usage(entries: list[dict[str, Any]]) -> tuple[int, int, dict[str, int], float]:
    http_requests = 0
    repairs = 0
    tokens = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    cost = 0.0
    for item in entries:
        http_requests += 1
        u = item.get("usage") if isinstance(item, dict) else None
        if isinstance(u, dict):
            for k in tokens:
                if isinstance(u.get(k), int):
                    tokens[k] += int(u[k])
            if isinstance(u.get("cost"), (int, float)):
                cost += float(u["cost"])
        if item.get("format_repairs"):
            repairs += int(item["format_repairs"])
    return http_requests, repairs, tokens, round(cost, 6)


def _extract_role_usage_from_events(events: tuple[dict[str, Any], ...]) -> tuple[int, int, dict[str, int], float]:
    http_requests = 0
    repairs = 0
    tokens = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    cost = 0.0
    for ev in events:
        if ev.get("event_type") == "role_decision":
            http_requests += int(ev.get("attempts_made", 1))
            repairs += int(ev.get("format_repairs", 0))
            u = ev.get("usage")
            if isinstance(u, dict):
                for k in tokens:
                    if isinstance(u.get(k), int):
                        tokens[k] += int(u[k])
                if isinstance(u.get("cost"), (int, float)):
                    cost += float(u["cost"])
    return http_requests, repairs, tokens, round(cost, 6)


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
) -> dict[str, Any]:
    """Run one matched episode in a fresh backend instance and return a normalized comparison row."""
    plugin, backend_sha, fault_source = _build_backend_plugin(
        backend=backend,
        fault_mode=fault_mode,
        seed=seed,
        scenario=scenario,
    )
    trace_path = (trace_dir / f"seed{seed}_{fault_mode}_{mode}.jsonl") if trace_dir is not None else None
    t0 = time.monotonic()
    http_requests = 0
    role_calls = 0
    format_repairs = 0
    tokens = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    cost_rub = 0.0
    model_name = "deterministic"

    try:
        if mode in {"fixed", "deterministic", "vlm_single"}:
            limits = RunLimits(
                max_actions=max_actions,
                max_pick_attempts=max_pick_attempts,
                timeout_s=timeout_s,
            )
            obs_res = plugin.invoke_tool("observe", {})
            if not obs_res.success or not isinstance(obs_res.output, dict):
                raise RuntimeError("initial observe failed")
            res_goal = resolve_goal_from_observation(instruction, obs_res.output, scenario=scenario)
            if res_goal.goal is None:
                raise RuntimeError(f"goal resolution failed: {res_goal.reason}")

            if mode == "fixed":
                planner: Any = FixedPlanPlanner()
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
                # Count all usage entries recorded by VLMPlanner (plus format repair events if any).
                usage_entries = [{"usage": u} for u in planner.usage_history]
                http_requests, _, tokens, cost_rub = _aggregate_usage(usage_entries)
            limits_dict = asdict(limits)
        else:
            wf_limits = WorkflowLimits(
                max_actions=max_actions,
                max_pick_attempts_per_goal=max_pick_attempts,
                timeout_s=timeout_s,
            )
            if mode == "deterministic_roles":
                decider: Any = DeterministicRoleDecider()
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
                # Prefer actual VLMRoleClient.call_history so failed HTTP attempts are included too.
                http_requests = len(decider.call_history)
                role_calls = len(decider.call_history)
                format_repairs = sum(1 for item in decider.call_history if item.get("attempt", 1) > 1)
                _, _, tokens, cost_rub = _aggregate_usage(decider.call_history)
            else:
                role_calls, format_repairs, tokens, cost_rub = _extract_role_usage_from_events(result.events)
                http_requests = 0
            limits_dict = asdict(wf_limits)
    finally:
        plugin.close()

    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
    fv = result.final_verify or {}
    return {
        "mode": mode,
        "planner_mode": result.planner_mode,
        "model": model_name,
        "backend_sha": backend_sha,
        "seed": seed,
        "scenario": scenario,
        "fault_mode": fault_mode,
        "fault_source": fault_source,
        "limits": limits_dict,
        "success": result.success,
        "reason": result.reason,
        "failure_domain": _classify_failure_domain(result.reason, result.success),
        "goal_satisfied": bool(fv.get("goal_satisfied", False)),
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
        "trace_path": str(trace_path) if trace_path is not None else None,
    }


def summarize_results(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregate per-mode pass rate, latency median/mean, requests, and cost."""
    by_mode: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_mode.setdefault(row["mode"], []).append(row)

    summary: dict[str, dict[str, Any]] = {}
    for mode, items in by_mode.items():
        latencies = [float(x["elapsed_ms"]) for x in items]
        passed = sum(1 for x in items if x["success"] and x["goal_satisfied"])
        summary[mode] = {
            "total": len(items),
            "passed": passed,
            "pass_rate": round(passed / len(items), 4) if items else 0.0,
            "avg_elapsed_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
            "p50_elapsed_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
            "total_http_requests": sum(int(x["http_requests"]) for x in items),
            "total_cost_rub": round(sum(float(x["cost_rub"]) for x in items), 6),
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
    rows: list[dict[str, Any]] = []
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

    summary = summarize_results(rows)
    if out_jsonl is not None:
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with out_jsonl.open("w", encoding="utf-8", newline="\n") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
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
