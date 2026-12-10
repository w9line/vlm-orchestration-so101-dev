"""CLI entrypoint: observe -> GoalResolver -> plan -> bounded loop -> FinalReport + JSONL."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from .contracts import Goal, PINNED_ORACLE_BACKEND_SHA, RunLimits
from .goal_resolver import build_transfer_goal, resolve_goal_from_observation
from .loop import _extract_observation, _safe_invoke, run
from .planners.deterministic import DeterministicPlanner
from .planners.vlm import VLMConfig, VLMPlanner

_DEFAULT_SMOKE_SCENE: dict[str, Any] = {
    "objects": [
        {"id": "red_cube_01", "color": "red", "kind": "cube"},
        {"id": "green_cube_01", "color": "green", "kind": "cube"},
        {"id": "blue_cube_01", "color": "blue", "kind": "cube"},
        {"id": "yellow_cube_01", "color": "yellow", "kind": "cube"},
        {"id": "green_container_01", "color": "green", "kind": "container"},
    ]
}


def parse_instruction_to_goal(
    instruction: str,
    scenario: str = "tabletop",
    observation: dict[str, Any] | None = None,
) -> Goal | None:
    """Resolve natural-language instruction against `observation` (or default tabletop scene if omitted)."""
    res = resolve_goal_from_observation(
        instruction,
        observation if observation is not None else _DEFAULT_SMOKE_SCENE,
        scenario=scenario,
    )
    return res.goal


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="so101-orchestrator",
        description="Run bounded SO-101 manipulation agent loop.",
    )
    parser.add_argument(
        "--instruction",
        default="Move red_cube_01 to left",
        help="Natural-language instruction for the transfer task.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Environment seed (default: 0).")
    parser.add_argument("--scenario", default="tabletop", help="Scenario name (default: tabletop).")
    parser.add_argument(
        "--backend",
        choices=("mock", "oracle", "oracle-fault", "oracle-object-lost"),
        default="mock",
        help="Execution backend plugin.",
    )
    parser.add_argument(
        "--planner",
        choices=("deterministic", "vlm"),
        default="deterministic",
        help="Planner implementation (deterministic baseline or OpenAI-compatible VLM).",
    )
    parser.add_argument(
        "--vlm-profile",
        choices=("routerai", "mtr", "local_qwen"),
        default="routerai",
        help="VLM endpoint profile (routerai/mtr=Gemini 3.1 Flash-Lite via RouterAI, local_qwen=127.0.0.1:8080).",
    )
    parser.add_argument("--vlm-base-url", default=None, help="Override VLM Chat Completions base URL.")
    parser.add_argument("--vlm-model", default=None, help="Override VLM model ID.")
    parser.add_argument("--vlm-api-key-env", default=None, help="Optional env var name holding key for custom --vlm-base-url.")
    parser.add_argument("--vlm-no-auth", action="store_true", help="Explicitly disable Bearer auth header for custom/local VLM endpoints.")
    parser.add_argument(
        "--vlm-frame-mode",
        choices=("none", "front", "wrist"),
        default="none",
        help="Optional camera frame attached to VLM requests (none=compact oracle state only).",
    )
    parser.add_argument("--vlm-timeout-s", type=float, default=60.0, help="Per-request VLM HTTP timeout.")
    parser.add_argument("--max-actions", type=int, default=6, help="Max motion actions per run.")
    parser.add_argument("--max-pick-attempts", type=int, default=2, help="Max pick attempts per run.")
    parser.add_argument("--timeout-s", type=float, default=120.0, help="Overall run timeout in seconds.")
    parser.add_argument(
        "--orchestrator-mode",
        choices=("single", "roles"),
        default="single",
        help="Execution loop architecture: existing single planner loop or nested six-role workflow.",
    )
    parser.add_argument("--role-config", type=Path, default=None, help="Optional JSON per-role routing overrides.")
    parser.add_argument("--trace-out", type=Path, default=None, help="Optional JSONL trace output path.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    limits = RunLimits(
        max_actions=args.max_actions,
        max_pick_attempts=args.max_pick_attempts,
        timeout_s=args.timeout_s,
    )

    if args.backend == "mock":
        from plugins.mock import MockOraclePlugin

        plugin = MockOraclePlugin(seed=args.seed, enable_release=True)
        backend_sha = "mock"
        fault_source = None
    elif args.backend in {"oracle", "oracle-fault", "oracle-object-lost"}:
        from plugins.oracle import (
            OraclePluginAdapter,
            SyntheticFirstGraspFaultPlugin,
            SyntheticFirstPlaceObjectLostPlugin,
        )

        base_plugin = OraclePluginAdapter(seed=args.seed, scenario=args.scenario)
        if args.backend == "oracle-fault":
            plugin = SyntheticFirstGraspFaultPlugin(base_plugin)
            fault_source = "injected_adapter_fault"
        elif args.backend == "oracle-object-lost":
            plugin = SyntheticFirstPlaceObjectLostPlugin(base_plugin)
            fault_source = "injected_adapter_fault"
        else:
            plugin = base_plugin
            fault_source = None
        backend_sha = PINNED_ORACLE_BACKEND_SHA
    else:  # pragma: no cover
        return 2

    try:
        # Ground instruction against live initial observation (no static blind guessing).
        obs_res, _ = _safe_invoke(plugin, "observe", {})
        observation = _extract_observation(obs_res) if obs_res is not None else None
        if observation is None:
            payload = {
                "success": False,
                "reason": "backend_unavailable",
                "explanation": "Initial observe failed before goal grounding.",
                "instruction": args.instruction,
                "steps_executed": 0,
            }
            print(json.dumps(payload, ensure_ascii=False))
            return 1

        if args.orchestrator_mode == "roles":
            from .roles import DeterministicRoleDecider, RoleRoutingConfig, VLMRoleClient, WorkflowLimits
            from .workflow import run_workflow

            if args.planner == "vlm":
                routing = RoleRoutingConfig.from_env(
                    profile=args.vlm_profile,
                    config_path=args.role_config,
                    timeout_s=args.vlm_timeout_s,
                )

                def _fetch_role_frame(camera: str) -> dict | None:
                    res = plugin.invoke_tool("get_frame", {"camera": camera})
                    return res.output if res.success else None

                decider = VLMRoleClient(routing, frame_provider=_fetch_role_frame)
            else:
                decider = DeterministicRoleDecider()

            wf_limits = WorkflowLimits(
                max_actions=max(args.max_actions, 10) if args.max_actions == 6 else args.max_actions,
                max_pick_attempts_per_goal=args.max_pick_attempts,
                timeout_s=args.timeout_s,
            )
            result = run_workflow(
                instruction=args.instruction,
                decider=decider,
                plugin=plugin,
                limits=wf_limits,
                seed=args.seed,
                scenario=args.scenario,
                backend_sha=backend_sha,
                fault_source=fault_source,
                trace_path=args.trace_out,
            )
        else:
            resolution = resolve_goal_from_observation(
                args.instruction,
                observation,
                scenario=args.scenario,
            )
            if resolution.goal is None:
                reason_code = resolution.reason or "ambiguous_goal"
                payload = {
                    "success": False,
                    "reason": reason_code,
                    "explanation": resolution.explanation,
                    "candidates": list(resolution.candidates),
                    "instruction": args.instruction,
                    "steps_executed": 0,
                    "trace_path": str(args.trace_out) if args.trace_out is not None else None,
                }
                if args.trace_out is not None:
                    args.trace_out.parent.mkdir(parents=True, exist_ok=True)
                    trace_event = {
                        "event_type": "final",
                        "seed": args.seed,
                        "scenario": args.scenario,
                        "backend_sha": backend_sha,
                        "planner_mode": args.planner,
                        "fault_source": fault_source,
                        "step": 0,
                        "success": False,
                        "reason": reason_code,
                        "steps_executed": 0,
                        "pick_attempts": 0,
                        "candidates": list(resolution.candidates),
                    }
                    args.trace_out.write_text(
                        json.dumps(trace_event, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
                print(json.dumps(payload, ensure_ascii=False))
                return 2

            if args.planner == "vlm":
                import os

                explicit_key = None
                if args.vlm_api_key_env:
                    explicit_key = os.getenv(args.vlm_api_key_env)
                    if not explicit_key and not args.vlm_no_auth:
                        raise ValueError(f"Env var {args.vlm_api_key_env!r} is missing or empty")

                vlm_cfg = VLMConfig.from_env(
                    profile=args.vlm_profile,
                    base_url=args.vlm_base_url,
                    model=args.vlm_model,
                    api_key=explicit_key,
                    auth_mode="none" if args.vlm_no_auth else None,
                    frame_mode=args.vlm_frame_mode,
                    timeout_s=args.vlm_timeout_s,
                )

                def _fetch_frame(camera: str) -> dict | None:
                    res = plugin.invoke_tool("get_frame", {"camera": camera})
                    return res.output if res.success else None

                planner = VLMPlanner(
                    vlm_cfg,
                    frame_provider=_fetch_frame if args.vlm_frame_mode != "none" else None,
                )
            else:
                planner = DeterministicPlanner()

            result = run(
                goal=resolution.goal,
                planner=planner,
                plugin=plugin,
                limits=limits,
                seed=args.seed,
                scenario=args.scenario,
                backend_sha=backend_sha,
                fault_source=fault_source,
                trace_path=args.trace_out,
            )
    finally:
        plugin.close()

    summary = {
        "run_id": result.run_id,
        "success": result.success,
        "reason": result.reason,
        "seed": result.seed,
        "scenario": result.scenario,
        "backend_sha": result.backend_sha,
        "planner_mode": result.planner_mode,
        "fault_source": result.fault_source,
        "steps_executed": result.steps_executed,
        "pick_attempts": result.pick_attempts,
        "final_verify": result.final_verify,
        "final_report": result.final_report.to_dict() if result.final_report else None,
        "trace_path": result.trace_path,
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
