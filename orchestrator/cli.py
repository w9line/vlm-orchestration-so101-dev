"""Minimal CLI entrypoint for running deterministic or oracle transfer scenarios."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Sequence

from .contracts import Goal, PINNED_ORACLE_BACKEND_SHA, RunLimits
from .loop import run
from .planners.deterministic import DeterministicPlanner
from .planners.vlm import VLMConfig, VLMPlanner

_OBJECT_ALIASES: dict[str, str] = {
    "red_cube_01": "red_cube_01",
    "red cube": "red_cube_01",
    "красный кубик": "red_cube_01",
    "красного кубика": "red_cube_01",
    "green_cube_01": "green_cube_01",
    "green cube": "green_cube_01",
    "зелёный кубик": "green_cube_01",
    "зеленый кубик": "green_cube_01",
    "blue_cube_01": "blue_cube_01",
    "blue cube": "blue_cube_01",
    "синий кубик": "blue_cube_01",
    "yellow_cube_01": "yellow_cube_01",
    "yellow cube": "yellow_cube_01",
    "жёлтый кубик": "yellow_cube_01",
    "желтый кубик": "yellow_cube_01",
}

_REGION_ALIASES: dict[str, str] = {
    "left": "left",
    "левую зону": "left",
    "влево": "left",
    "слева": "left",
    "right": "right",
    "правую зону": "right",
    "вправо": "right",
    "справа": "right",
    "center": "center",
    "центр": "center",
}


def build_transfer_goal(instruction: str, object_id: str, region: str, scenario: str = "tabletop") -> Goal:
    """Create a verified transfer Goal matching the OracleBackend composite predicate."""
    predicate = {
        "all": [
            {"predicate": "in_region", "object": object_id, "region": region},
            {"predicate": "gripper_empty"},
            {"predicate": "stable", "object": object_id},
        ]
    }
    return Goal(
        instruction=instruction,
        predicate=predicate,
        target_object=object_id,
        destination={"kind": "region", "region": region},
        scenario=scenario,
    )


def parse_instruction_to_goal(instruction: str, scenario: str = "tabletop") -> Goal | None:
    """Restricted deterministic parser for smoke runs; returns None on ambiguity or unknown targets."""
    text = re.sub(r"\s+", " ", instruction.strip().lower())
    if not text:
        return None

    matched_objects = {
        obj_id for alias, obj_id in _OBJECT_ALIASES.items() if alias in text
    }
    matched_regions = {
        region for alias, region in _REGION_ALIASES.items() if re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", text)
    }

    if len(matched_objects) != 1 or len(matched_regions) != 1:
        return None

    return build_transfer_goal(
        instruction=instruction.strip(),
        object_id=next(iter(matched_objects)),
        region=next(iter(matched_regions)),
        scenario=scenario,
    )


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
        choices=("mock", "oracle", "oracle-fault"),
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
    parser.add_argument("--trace-out", type=Path, default=None, help="Optional JSONL trace output path.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    goal = parse_instruction_to_goal(args.instruction, scenario=args.scenario)
    if goal is None:
        payload = {
            "success": False,
            "reason": "ambiguous_goal",
            "instruction": args.instruction,
            "steps_executed": 0,
        }
        print(json.dumps(payload, ensure_ascii=False))
        return 2

    limits = RunLimits(
        max_actions=args.max_actions,
        max_pick_attempts=args.max_pick_attempts,
        timeout_s=args.timeout_s,
    )

    if args.backend == "mock":
        from plugins.mock import MockOraclePlugin

        plugin = MockOraclePlugin(seed=args.seed)
        backend_sha = "mock"
        fault_source = None
    elif args.backend in {"oracle", "oracle-fault"}:
        from plugins.oracle import OraclePluginAdapter, SyntheticFirstGraspFaultPlugin

        base_plugin = OraclePluginAdapter(seed=args.seed, scenario=args.scenario)
        if args.backend == "oracle-fault":
            plugin = SyntheticFirstGraspFaultPlugin(base_plugin)
            fault_source = "injected_adapter_fault"
        else:
            plugin = base_plugin
            fault_source = None
        backend_sha = PINNED_ORACLE_BACKEND_SHA
    else:  # pragma: no cover
        return 2

    if args.planner == "vlm":
        vlm_cfg = VLMConfig.from_env(
            profile=args.vlm_profile,
            base_url=args.vlm_base_url,
            model=args.vlm_model,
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

    try:
        result = run(
            goal=goal,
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
        "trace_path": result.trace_path,
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
