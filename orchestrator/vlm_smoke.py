"""Sequential live smoke runner for MTR (DeepSeek-V4.1-Flash) or local Qwen VLM.

Designed to stay well within MTR's 100 req/day and sequential-client limits:
1. GET /models
2. Visual-only two-frame probe on MuJoCo seed=0 (no textual scene_state/held_object_id):
   - Frame A (before pick): expects pick(red_cube_01) from image alone
   - Frame B (after physical pick, cube held in gripper): expects place(left) from image alone
3. Full-context recovery run with injected first GRASP_FAILED (injected_adapter_fault).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

from .cli import build_transfer_goal
from .contracts import Decision, PINNED_ORACLE_BACKEND_SHA, RunLimits, ToolSpec
from .loop import run
from .planners.vlm import (
    SYSTEM_PROMPT,
    VLMConfig,
    VLMPlanner,
    _default_http_post,
    _extract_json_object,
    encode_rgb8_base64_to_png_data_url,
)


def _visual_only_decision(
    planner: VLMPlanner,
    *,
    instruction: str,
    allowed_tools: list[ToolSpec],
    frame: dict[str, Any],
    transport=None,
) -> tuple[Decision, float]:
    """Query VLM with ONLY the camera PNG frame + instruction + tool schemas (no textual scene state)."""
    data_url = encode_rgb8_base64_to_png_data_url(
        rgb_b64=frame["data_base64"],
        width=int(frame["width"]),
        height=int(frame["height"]),
    )
    prompt_payload = {
        "goal_instruction": instruction,
        "known_object_ids": ["red_cube_01", "green_cube_01", "blue_cube_01", "yellow_cube_01"],
        "known_regions": ["left", "center", "right"],
        "note": "No textual scene state is provided. Decide strictly from the attached front camera image.",
        "allowed_tools": [spec.to_dict() for spec in allowed_tools],
    }
    payload = {
        "model": planner.config.model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": json.dumps(prompt_payload, ensure_ascii=False)},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            },
        ],
        "temperature": planner.config.temperature,
        "max_tokens": planner.config.max_tokens,
    }
    url = f"{planner.config.base_url.rstrip('/')}/chat/completions"
    t0 = time.monotonic()
    resp = (transport or _default_http_post)(url, payload, planner._headers(), planner.config.timeout_s)
    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
    content = resp["choices"][0]["message"]["content"]
    return Decision.from_dict(_extract_json_object(content)), elapsed_ms


def run_visual_two_frame_probe(
    planner: VLMPlanner,
    plugin: Any,
    *,
    camera: str = "front",
    transport=None,
) -> dict[str, Any]:
    """Verify VLM distinguishes two real MuJoCo frames without textual scene_state."""
    allowed = [spec for spec in plugin.list_tools() if spec.name in {"pick", "place"}]
    instruction = "Move red_cube_01 to left"

    frame_before_res = plugin.invoke_tool("get_frame", {"camera": camera})
    if not frame_before_res.success:
        return {"passed": False, "error": "frame_before_unavailable"}
    dec_before, ms_before = _visual_only_decision(
        planner,
        instruction=instruction,
        allowed_tools=allowed,
        frame=frame_before_res.output,
        transport=transport,
    )

    pick_res = plugin.invoke_tool("pick", {"target": "red_cube_01"})
    if not pick_res.success:
        return {"passed": False, "error": "probe_pick_failed"}

    frame_holding_res = plugin.invoke_tool("get_frame", {"camera": camera})
    if not frame_holding_res.success:
        return {"passed": False, "error": "frame_holding_unavailable"}
    dec_holding, ms_holding = _visual_only_decision(
        planner,
        instruction=instruction,
        allowed_tools=allowed,
        frame=frame_holding_res.output,
        transport=transport,
    )

    before_ok = dec_before.type == "tool_call" and dec_before.tool == "pick" and dec_before.arguments == {"target": "red_cube_01"}
    holding_ok = (
        dec_holding.type == "tool_call"
        and dec_holding.tool == "place"
        and dec_holding.arguments == {"destination": {"kind": "region", "region": "left"}}
    )
    return {
        "passed": before_ok and holding_ok,
        "frame_before_decision": dec_before.to_dict(),
        "frame_before_ms": ms_before,
        "frame_holding_decision": dec_holding.to_dict(),
        "frame_holding_ms": ms_holding,
    }


def _summarize_usage(records: list[dict[str, Any]]) -> dict[str, Any]:
    prompt_tokens = sum(int(r.get("prompt_tokens", 0) or 0) for r in records)
    completion_tokens = sum(int(r.get("completion_tokens", 0) or 0) for r in records)
    total_tokens = sum(int(r.get("total_tokens", 0) or 0) for r in records)
    costs = [float(r["cost"]) for r in records if isinstance(r.get("cost"), (int, float))]
    return {
        "requests": len(records),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "reported_cost": round(sum(costs), 6) if costs else None,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sequential live VLM smoke against MuJoCo seed=0.")
    parser.add_argument("--profile", choices=("routerai", "mtr", "local_qwen"), default="routerai")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--frame-mode", choices=("none", "front", "wrist"), default="front")
    parser.add_argument("--timeout-s", type=float, default=60.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trace-dir", type=Path, default=Path("artifacts/local/vlm_smoke"))
    args = parser.parse_args(argv)

    run_start = time.monotonic()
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

    from plugins.oracle import OraclePluginAdapter, SyntheticFirstGraspFaultPlugin

    # 2. Visual-only two-frame probe (proves VLM actually uses the image, not textual oracle state)
    visual_probe: dict[str, Any] | None = None
    if args.frame_mode != "none":
        probe_plugin = OraclePluginAdapter(seed=args.seed, scenario="tabletop")
        try:
            visual_probe = run_visual_two_frame_probe(probe_planner, probe_plugin, camera=args.frame_mode)
        finally:
            probe_plugin.close()

    # 3. Full-context recovery run with injected first GRASP_FAILED
    base_plugin = OraclePluginAdapter(seed=args.seed, scenario="tabletop")
    plugin = SyntheticFirstGraspFaultPlugin(base_plugin, fail_pick_call_number=1)

    def _fetch_frame(camera: str) -> dict | None:
        res = plugin.invoke_tool("get_frame", {"camera": camera})
        return res.output if res.success else None

    planner = VLMPlanner(cfg, frame_provider=_fetch_frame if args.frame_mode != "none" else None)
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")
    trace_path = args.trace_dir / f"vlm_{args.profile}_{args.frame_mode}_seed{args.seed}_recovery.jsonl"

    t_rec = time.monotonic()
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
    recovery_elapsed_s = round(time.monotonic() - t_rec, 2)

    step_sequence = [
        {
            "step": ev.get("step"),
            "tool": ev.get("tool_call", {}).get("tool"),
            "arguments": ev.get("tool_call", {}).get("arguments"),
            "status": ev.get("status"),
            "error_code": (ev.get("error") or {}).get("code"),
            "planning_ms": ev.get("planning_ms"),
            "execution_ms": ev.get("execution_ms"),
        }
        for ev in result.events
        if ev.get("event_type") == "step"
    ]

    report = {
        "profile": args.profile,
        "base_url": cfg.base_url,
        "model": cfg.model,
        "frame_mode": cfg.frame_mode,
        "models_check_ms": models_ms,
        "models_found_count": len(model_ids),
        "target_model_listed": cfg.model in model_ids if model_ids else None,
        "visual_two_frame_probe": visual_probe,
        "recovery_success": result.success,
        "recovery_reason": result.reason,
        "recovery_elapsed_s": recovery_elapsed_s,
        "total_elapsed_s": round(time.monotonic() - run_start, 2),
        "steps_executed": result.steps_executed,
        "pick_attempts": result.pick_attempts,
        "step_sequence": step_sequence,
        "final_verify": result.final_verify,
        "recovery_usage": _summarize_usage(planner.usage_history),
        "trace_path": result.trace_path,
    }
    print(json.dumps(report, ensure_ascii=False))
    overall_ok = result.success and (visual_probe is None or bool(visual_probe.get("passed")))
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
