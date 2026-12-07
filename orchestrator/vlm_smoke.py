"""Sequential live smoke runner for MTR (DeepSeek-V4.1-Flash) or local Qwen VLM.

Designed to stay well within MTR's 100 req/day and sequential-client limits:
1. GET /models
2. Two distinct MuJoCo front frames (before and after pick) + valid tool selection
3. One recorded recovery run with injected first GRASP_FAILED
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Sequence

from .cli import build_transfer_goal
from .contracts import PINNED_ORACLE_BACKEND_SHA, RunLimits
from .loop import run
from .planners.vlm import VLMConfig, VLMPlanner


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sequential live VLM smoke against MuJoCo seed=0.")
    parser.add_argument("--profile", choices=("mtr", "local_qwen"), default="mtr")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--frame-mode", choices=("none", "front", "wrist"), default="front")
    parser.add_argument("--timeout-s", type=float, default=60.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trace-dir", type=Path, default=Path("artifacts/local/vlm_smoke"))
    args = parser.parse_args(argv)

    cfg = VLMConfig.from_env(
        profile=args.profile,
        base_url=args.base_url,
        model=args.model,
        frame_mode=args.frame_mode,
        timeout_s=args.timeout_s,
    )
    probe_planner = VLMPlanner(cfg)

    # 1. Sequential /models check
    t0 = time.monotonic()
    models_resp = probe_planner.check_models()
    models_ms = round((time.monotonic() - t0) * 1000.0, 2)
    model_ids = [m.get("id") for m in models_resp.get("data", []) if isinstance(m, dict)]

    # 2. Live MuJoCo recovery run (tests two distinct frames: before pick & while holding, plus GRASP_FAILED recovery)
    from plugins.oracle import OraclePluginAdapter, SyntheticFirstGraspFaultPlugin

    base_plugin = OraclePluginAdapter(seed=args.seed, scenario="tabletop")
    plugin = SyntheticFirstGraspFaultPlugin(base_plugin, fail_pick_call_number=1)

    def _fetch_frame(camera: str) -> dict | None:
        res = plugin.invoke_tool("get_frame", {"camera": camera})
        return res.output if res.success else None

    planner = VLMPlanner(cfg, frame_provider=_fetch_frame if args.frame_mode != "none" else None)
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")
    trace_path = args.trace_dir / f"vlm_{args.profile}_{args.frame_mode}_seed{args.seed}_recovery.jsonl"

    try:
        result = run(
            goal,
            planner,
            plugin,
            limits=RunLimits(max_actions=6, max_pick_attempts=2, timeout_s=max(120.0, args.timeout_s * 4)),
            seed=args.seed,
            scenario="tabletop",
            backend_sha=PINNED_ORACLE_BACKEND_SHA,
            fault_source="injected_adapter_fault",
            trace_path=trace_path,
        )
    finally:
        plugin.close()

    report = {
        "profile": args.profile,
        "model": cfg.model,
        "frame_mode": cfg.frame_mode,
        "models_check_ms": models_ms,
        "models_found_count": len(model_ids),
        "target_model_listed": cfg.model in model_ids if model_ids else None,
        "recovery_success": result.success,
        "recovery_reason": result.reason,
        "steps_executed": result.steps_executed,
        "pick_attempts": result.pick_attempts,
        "trace_path": result.trace_path,
    }
    print(json.dumps(report, ensure_ascii=False))
    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
