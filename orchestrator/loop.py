"""Deterministic bounded agent loop: observe -> plan -> validate -> act -> observe -> verify."""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

from .contracts import (
    Decision,
    Goal,
    Planner,
    RobotPlugin,
    RunLimits,
    RunResult,
    StepContext,
    ToolCall,
    ToolResult,
    ToolSpec,
    ToolValidationError,
    validate_tool_call,
)


def _compact_observation(obs: dict[str, Any] | None) -> dict[str, Any] | None:
    """Strip bulky/sensitive fields (e.g. raw images) and keep semantic state for logs."""
    if not isinstance(obs, dict):
        return None
    objects_summary = []
    for obj in obs.get("objects", ()):
        if isinstance(obj, dict):
            objects_summary.append(
                {
                    "id": obj.get("id"),
                    "color": obj.get("color"),
                    "kind": obj.get("kind"),
                    "region": obj.get("region"),
                    "held": obj.get("held"),
                    "stable": obj.get("stable"),
                }
            )
    return {
        "sim_time_s": obs.get("sim_time_s"),
        "gripper": obs.get("gripper"),
        "held_object_id": obs.get("held_object_id"),
        "objects": objects_summary,
    }


def _extract_observation(result: ToolResult) -> dict[str, Any] | None:
    if not result.success:
        return None
    if isinstance(result.output, dict) and "objects" in result.output:
        return result.output
    if isinstance(result.state_after, dict) and "objects" in result.state_after:
        return result.state_after
    return None


def _evaluate_verify(verify_result: ToolResult, observation: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Check outer ToolResult.success, inner output.success, status=='satisfied', and gripper release."""
    outer_ok = bool(verify_result.success)
    output = verify_result.output if isinstance(verify_result.output, dict) else {}
    inner_ok = output.get("success") is True
    pred_status = output.get("status", "unknown")
    gripper = observation.get("gripper")
    held_id = observation.get("held_object_id")
    gripper_released = held_id is None and gripper != "holding"

    # Status "unknown" is preserved in logs and never counted as success.
    goal_met = outer_ok and inner_ok and pred_status == "satisfied" and gripper_released
    summary = {
        "action_id": verify_result.action_id,
        "tool_success": outer_ok,
        "predicate_success": inner_ok,
        "status": pred_status,
        "gripper_released": gripper_released,
        "goal_satisfied": goal_met,
        "error": verify_result.error.to_dict() if verify_result.error else None,
    }
    return goal_met, summary


def _safe_invoke(plugin: RobotPlugin, name: str, arguments: dict[str, Any]) -> tuple[ToolResult | None, str | None]:
    try:
        return plugin.invoke_tool(name, arguments), None
    except Exception as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"


def _write_trace(trace_path: Path, events: list[dict[str, Any]]) -> None:
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with trace_path.open("w", encoding="utf-8", newline="\n") as fh:
        for event in events:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")


def run(
    goal: Goal,
    planner: Planner,
    plugin: RobotPlugin,
    *,
    limits: RunLimits | None = None,
    seed: int = 0,
    scenario: str | None = None,
    backend_sha: str = "unknown",
    fault_source: str | None = None,
    trace_path: str | Path | None = None,
) -> RunResult:
    """Execute one bounded observe -> plan -> validate -> act -> verify episode."""
    limits = limits or RunLimits()
    run_id = uuid.uuid4().hex[:12]
    scenario_name = scenario or goal.scenario
    planner_mode = getattr(planner, "mode", "unknown")
    start_monotonic = time.monotonic()

    events: list[dict[str, Any]] = []
    actions_executed = 0
    pick_attempts = 0
    last_step_summary: dict[str, Any] | None = None
    last_verify_summary: dict[str, Any] | None = None
    current_obs: dict[str, Any] | None = None

    def _base_event(event_type: str, step: int) -> dict[str, Any]:
        return {
            "run_id": run_id,
            "event_type": event_type,
            "seed": seed,
            "scenario": scenario_name,
            "backend_sha": backend_sha,
            "planner_mode": planner_mode,
            "fault_source": fault_source,
            "step": step,
        }

    def _finish(success: bool, reason: str) -> RunResult:
        final_event = {
            **_base_event("final", actions_executed),
            "success": success,
            "reason": reason,
            "steps_executed": actions_executed,
            "pick_attempts": pick_attempts,
            "verify": last_verify_summary,
            "observation": _compact_observation(current_obs),
            "elapsed_ms": round((time.monotonic() - start_monotonic) * 1000.0, 2),
        }
        events.append(final_event)
        trace_str: str | None = None
        if trace_path is not None:
            path_obj = Path(trace_path)
            _write_trace(path_obj, events)
            trace_str = str(path_obj)
        return RunResult(
            run_id=run_id,
            success=success,
            reason=reason,
            seed=seed,
            scenario=scenario_name,
            backend_sha=backend_sha,
            planner_mode=planner_mode,
            steps_executed=actions_executed,
            pick_attempts=pick_attempts,
            final_verify=last_verify_summary,
            final_observation=_compact_observation(current_obs),
            trace_path=trace_str,
            fault_source=fault_source,
            events=tuple(events),
        )

    # 1. Discover dynamic tool registry and filter planner-facing motion tools.
    try:
        all_specs = plugin.list_tools()
    except Exception as exc:  # noqa: BLE001
        events.append({**_base_event("error", 0), "error": {"code": "BACKEND_UNAVAILABLE", "message": str(exc)}})
        return _finish(False, "backend_unavailable")

    allowed_by_name: dict[str, ToolSpec] = {
        spec.name: spec for spec in all_specs if spec.name in limits.allowed_motion_tools
    }
    allowed_tuple = tuple(allowed_by_name[name] for name in sorted(allowed_by_name))

    # 2. Initial observe + independent verify.
    obs_res, obs_exc = _safe_invoke(plugin, "observe", {})
    if obs_exc is not None or obs_res is None:
        events.append({**_base_event("initial_observe", 0), "status": "failed", "error": {"code": "BACKEND_UNAVAILABLE", "message": obs_exc or "observe failed"}})
        return _finish(False, "backend_unavailable")
    current_obs = _extract_observation(obs_res)
    if current_obs is None:
        events.append({
            **_base_event("initial_observe", 0),
            "action_id": obs_res.action_id,
            "status": obs_res.status,
            "error": obs_res.error.to_dict() if obs_res.error else {"code": "INVALID_OBSERVATION", "message": "observe returned no world state"},
        })
        return _finish(False, "backend_unavailable")

    ver_res, ver_exc = _safe_invoke(plugin, "verify", {"predicate": goal.predicate})
    if ver_exc is not None or ver_res is None:
        events.append({**_base_event("initial_verify", 0), "status": "failed", "error": {"code": "BACKEND_UNAVAILABLE", "message": ver_exc or "verify failed"}})
        return _finish(False, "backend_unavailable")
    goal_met, last_verify_summary = _evaluate_verify(ver_res, current_obs)
    events.append({
        **_base_event("initial_check", 0),
        "action_id": ver_res.action_id,
        "observation": _compact_observation(current_obs),
        "verify": last_verify_summary,
    })
    if goal_met:
        return _finish(True, "goal_satisfied")

    # 3. Main bounded step loop.
    while True:
        if (time.monotonic() - start_monotonic) >= limits.timeout_s:
            return _finish(False, "timeout_exceeded")
        if actions_executed >= limits.max_actions:
            return _finish(False, "action_budget_exhausted")

        step_num = actions_executed + 1
        repair_error: str | None = None
        decision: Decision | None = None
        validated_call: ToolCall | None = None
        planning_ms = 0.0
        max_attempts = 1 + (limits.max_format_repairs if planner_mode != "deterministic" else 0)

        for _ in range(max_attempts):
            ctx = StepContext(
                instruction=goal.instruction,
                goal=goal,
                allowed_tools=allowed_tuple,
                observation=current_obs,
                last_step=last_step_summary,
                step_index=step_num,
                remaining_actions=limits.max_actions - actions_executed,
                remaining_pick_attempts=max(0, limits.max_pick_attempts - pick_attempts),
                format_repair_error=repair_error,
            )
            t0 = time.monotonic()
            try:
                decision = planner.choose(ctx)
            except Exception as exc:  # noqa: BLE001
                planning_ms += (time.monotonic() - t0) * 1000.0
                repair_error = f"planner_exception: {exc}"
                decision = None
                continue
            planning_ms += (time.monotonic() - t0) * 1000.0

            if decision.type == "stop":
                events.append({
                    **_base_event("step", step_num),
                    "decision": decision.to_dict(),
                    "planning_ms": round(planning_ms, 2),
                    "execution_ms": 0.0,
                    "status": "stopped",
                    "reason": decision.reason,
                })
                return _finish(False, decision.reason or "planner_stopped")

            call = decision.as_tool_call()
            try:
                validate_tool_call(call, allowed_by_name)
                validated_call = call
                break
            except ToolValidationError as exc:
                repair_error = f"{exc.code}: {exc.message}"
                validated_call = None

        if validated_call is None:
            reason = "unknown_tool" if (repair_error or "").startswith("UNKNOWN_OR_DISALLOWED_TOOL") else "invalid_arguments"
            events.append({
                **_base_event("step", step_num),
                "decision": decision.to_dict() if decision else None,
                "planning_ms": round(planning_ms, 2),
                "execution_ms": 0.0,
                "status": "rejected",
                "error": {"code": reason.upper(), "message": repair_error or "invalid decision", "retryable": False},
                "reason": reason,
            })
            return _finish(False, reason)

        # Check pick-specific budget BEFORE dispatch.
        if validated_call.tool == "pick" and pick_attempts >= limits.max_pick_attempts:
            events.append({
                **_base_event("step", step_num),
                "tool_call": validated_call.to_dict(),
                "planning_ms": round(planning_ms, 2),
                "execution_ms": 0.0,
                "status": "blocked_budget",
                "reason": "pick_budget_exhausted",
            })
            return _finish(False, "pick_budget_exhausted")

        # Execute validated tool call.
        t_exec = time.monotonic()
        act_res, act_exc = _safe_invoke(plugin, validated_call.tool, validated_call.arguments)
        exec_ms = (time.monotonic() - t_exec) * 1000.0

        actions_executed += 1
        if validated_call.tool == "pick":
            pick_attempts += 1

        if act_exc is not None or act_res is None:
            events.append({
                **_base_event("step", step_num),
                "tool_call": validated_call.to_dict(),
                "planning_ms": round(planning_ms, 2),
                "execution_ms": round(exec_ms, 2),
                "status": "failed",
                "error": {"code": "BACKEND_EXCEPTION", "message": act_exc or "invoke failed", "retryable": False},
            })
            # State is unknown after exception/timeout -> require fresh observe before continuing.
            obs_after, obs_after_exc = _safe_invoke(plugin, "observe", {})
            fresh_obs = _extract_observation(obs_after) if (obs_after and obs_after_exc is None) else None
            if fresh_obs is None:
                return _finish(False, "backend_unavailable")
            current_obs = fresh_obs
            last_step_summary = {
                "step": step_num,
                "tool_call": validated_call.to_dict(),
                "status": "failed",
                "error": {"code": "BACKEND_EXCEPTION", "message": act_exc or "invoke failed", "retryable": False},
            }
            continue

        # Always refresh world state via fresh observe after every action.
        obs_after, obs_after_exc = _safe_invoke(plugin, "observe", {})
        fresh_obs = _extract_observation(obs_after) if (obs_after and obs_after_exc is None) else None
        if fresh_obs is None:
            events.append({
                **_base_event("step", step_num),
                "action_id": act_res.action_id,
                "tool_call": validated_call.to_dict(),
                "status": act_res.status,
                "error": act_res.error.to_dict() if act_res.error else None,
                "planning_ms": round(planning_ms, 2),
                "execution_ms": round(exec_ms, 2),
                "post_observe_error": obs_after_exc or (obs_after.error.to_dict() if obs_after and obs_after.error else "missing_observation"),
            })
            return _finish(False, "backend_unavailable")
        current_obs = fresh_obs

        # Independent verify after fresh observe.
        ver_after, ver_after_exc = _safe_invoke(plugin, "verify", {"predicate": goal.predicate})
        if ver_after_exc is not None or ver_after is None:
            events.append({
                **_base_event("step", step_num),
                "action_id": act_res.action_id,
                "tool_call": validated_call.to_dict(),
                "status": act_res.status,
                "planning_ms": round(planning_ms, 2),
                "execution_ms": round(exec_ms, 2),
                "observation": _compact_observation(current_obs),
                "post_verify_error": ver_after_exc or "verify_failed",
            })
            return _finish(False, "backend_unavailable")

        goal_met, last_verify_summary = _evaluate_verify(ver_after, current_obs)
        err_dict = (
            {
                "code": act_res.error.code,
                "message": act_res.error.message,
                "retryable": act_res.error.retryable,
                "details": act_res.error.details,
            }
            if act_res.error
            else None
        )
        step_event = {
            **_base_event("step", step_num),
            "action_id": act_res.action_id,
            "tool_call": validated_call.to_dict(),
            "status": act_res.status,
            "error": err_dict,
            "planning_ms": round(planning_ms, 2),
            "execution_ms": round(exec_ms, 2),
            "observation": _compact_observation(current_obs),
            "verify": last_verify_summary,
        }
        events.append(step_event)
        last_step_summary = {
            "step": step_num,
            "action_id": act_res.action_id,
            "tool_call": validated_call.to_dict(),
            "status": act_res.status,
            "error": err_dict,
            "verify_satisfied": goal_met,
        }

        # Success on the final allowed action still counts as success.
        if goal_met:
            return _finish(True, "goal_satisfied")
