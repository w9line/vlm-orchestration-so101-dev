"""Deterministic bounded agent loop: observe -> plan -> validate -> act -> observe -> verify."""
from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Any

from .contracts import (
    Decision,
    ErrorInfo,
    FrameUnavailableError,
    Goal,
    Planner,
    PlannerTransportError,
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

_SAFE_CODE_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_ALLOWED_FAULT_SOURCES = frozenset({"injected_adapter_fault", "natural_backend_fault"})


def _sanitize_code(value: Any, default: str = "UNSPECIFIED") -> str:
    if isinstance(value, str) and _SAFE_CODE_RE.fullmatch(value):
        return value
    return default


def _safe_error_dict(error: ErrorInfo | None) -> dict[str, Any] | None:
    """Serialize ToolResult.error using a strict allowlist (no raw message or arbitrary details)."""
    if error is None:
        return None
    out: dict[str, Any] = {
        "code": _sanitize_code(error.code, "UNKNOWN_ERROR"),
        "retryable": bool(error.retryable),
    }
    if isinstance(error.details, dict):
        details_out: dict[str, Any] = {}
        fs = error.details.get("fault_source")
        if isinstance(fs, str) and fs in _ALLOWED_FAULT_SOURCES:
            details_out["fault_source"] = fs
        if isinstance(error.details.get("synthetic_interface_fault"), bool):
            details_out["synthetic_interface_fault"] = error.details["synthetic_interface_fault"]
        if isinstance(error.details.get("attempt"), int) and not isinstance(error.details.get("attempt"), bool):
            details_out["attempt"] = error.details["attempt"]
        if details_out:
            out["details"] = details_out
    return out


def _compact_observation(obs: dict[str, Any] | None) -> dict[str, Any] | None:
    """Strict allowlist projection of WorldState for JSONL logs (never stores images or secrets)."""
    if not isinstance(obs, dict):
        return None
    objects_summary = []
    for obj in obs.get("objects", ()):
        if isinstance(obj, dict):
            objects_summary.append(
                {
                    "id": _sanitize_code(obj.get("id"), "unknown_obj"),
                    "color": _sanitize_code(obj.get("color"), "unknown") if obj.get("color") is not None else None,
                    "kind": _sanitize_code(obj.get("kind"), "unknown") if obj.get("kind") is not None else None,
                    "region": _sanitize_code(obj.get("region"), "unknown") if obj.get("region") is not None else None,
                    "held": bool(obj.get("held", False)),
                    "stable": obj.get("stable") if isinstance(obj.get("stable"), bool) else None,
                }
            )
    held_raw = obs.get("held_object_id")
    return {
        "sim_time_s": float(obs["sim_time_s"]) if isinstance(obs.get("sim_time_s"), (int, float)) else None,
        "gripper": _sanitize_code(obs.get("gripper"), "missing") if "gripper" in obs else None,
        "held_object_id": _sanitize_code(held_raw, "unknown_obj") if isinstance(held_raw, str) else None,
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


def _extract_goal_target_and_destination(goal: Goal) -> tuple[str | None, dict[str, Any] | None]:
    target = goal.target_object
    destination = goal.destination
    if target and destination:
        return target, destination
    pred = goal.predicate
    leaves = pred.get("all", [pred]) if isinstance(pred, dict) else []
    for leaf in leaves:
        if isinstance(leaf, dict) and leaf.get("predicate") == "in_region":
            target = target or (leaf.get("object") if isinstance(leaf.get("object"), str) else None)
            region = leaf.get("region")
            if destination is None and isinstance(region, str) and region:
                destination = {"kind": "region", "region": region}
    return target, destination


def _validate_state_preconditions(call: ToolCall, goal: Goal, observation: dict[str, Any]) -> str | None:
    """Enforce scene-state safety invariants before dispatching a motion tool to the plugin."""
    if "gripper" not in observation or "held_object_id" not in observation or "objects" not in observation:
        return "MISSING_OBSERVATION_FIELDS"

    gripper = observation["gripper"]
    held_id = observation["held_object_id"]
    objects = observation["objects"]
    if not isinstance(objects, (list, tuple)):
        return "INVALID_OBSERVATION_OBJECTS"
    object_ids = {obj.get("id") for obj in objects if isinstance(obj, dict) and isinstance(obj.get("id"), str)}

    goal_target, goal_destination = _extract_goal_target_and_destination(goal)

    if call.tool == "pick":
        # Allow start on open/closed or oracle's initial half-open "unknown" ONLY when held_object_id is explicitly None.
        if held_id is not None or gripper == "holding":
            return "GRIPPER_OCCUPIED"
        if gripper not in {"open", "closed", "unknown"}:
            return "INVALID_GRIPPER_STATE"
        target = call.arguments.get("target")
        if target not in object_ids:
            return "TARGET_NOT_IN_SCENE"
        if goal_target is not None and target != goal_target:
            return "TARGET_MISMATCH"
        return None

    if call.tool == "place":
        if held_id is None or gripper != "holding":
            return "GRIPPER_EMPTY"
        if goal_target is not None and held_id != goal_target:
            return "HELD_OBJECT_MISMATCH"
        if goal_destination is not None and call.arguments.get("destination") != goal_destination:
            return "DESTINATION_MISMATCH"
        return None

    return None


def _evaluate_verify(verify_result: ToolResult, observation: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Check outer ToolResult.success, inner output.success, status=='satisfied', and confirmed release.

    Confirmed gripper release requires explicit presence of both `gripper` and `held_object_id`,
    with `held_object_id is None` and `gripper in {"open", "closed"}` (so startup `unknown` or
    missing fields never count as confirmed release).
    """
    outer_ok = bool(verify_result.success)
    output = verify_result.output if isinstance(verify_result.output, dict) else {}
    inner_ok = output.get("success") is True
    pred_status = _sanitize_code(output.get("status", "unknown"), "unknown")

    has_fields = ("gripper" in observation) and ("held_object_id" in observation)
    gripper = observation.get("gripper")
    held_id = observation.get("held_object_id")
    gripper_released = bool(has_fields and held_id is None and gripper in {"open", "closed"})

    goal_met = outer_ok and inner_ok and pred_status == "satisfied" and gripper_released
    summary = {
        "action_id": _sanitize_code(verify_result.action_id, "unknown"),
        "tool_success": outer_ok,
        "predicate_success": inner_ok,
        "status": pred_status,
        "gripper_released": gripper_released,
        "goal_satisfied": goal_met,
        "error": _safe_error_dict(verify_result.error),
    }
    return goal_met, summary


def _safe_invoke(plugin: RobotPlugin, name: str, arguments: dict[str, Any]) -> tuple[ToolResult | None, str | None]:
    try:
        return plugin.invoke_tool(name, arguments), None
    except Exception as exc:  # noqa: BLE001
        return None, _sanitize_code(type(exc).__name__, "BACKEND_EXCEPTION")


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
    scenario_name = _sanitize_code(scenario or goal.scenario, "tabletop")
    planner_mode = _sanitize_code(getattr(planner, "mode", "unknown"), "unknown")
    safe_backend_sha = _sanitize_code(backend_sha, "unknown")
    safe_fault_source = fault_source if fault_source in _ALLOWED_FAULT_SOURCES else None
    start_monotonic = time.monotonic()

    events: list[dict[str, Any]] = []
    actions_executed = 0
    pick_attempts = 0
    last_step_summary: dict[str, Any] | None = None
    last_verify_summary: dict[str, Any] | None = None
    current_obs: dict[str, Any] | None = None

    def _deadline_exceeded() -> bool:
        return (time.monotonic() - start_monotonic) >= limits.timeout_s

    def _base_event(event_type: str, step: int) -> dict[str, Any]:
        return {
            "run_id": run_id,
            "event_type": event_type,
            "seed": int(seed),
            "scenario": scenario_name,
            "backend_sha": safe_backend_sha,
            "planner_mode": planner_mode,
            "fault_source": safe_fault_source,
            "step": step,
        }

    def _finish(success: bool, reason: str) -> RunResult:
        safe_reason = _sanitize_code(reason, "stopped")
        final_event = {
            **_base_event("final", actions_executed),
            "success": success,
            "reason": safe_reason,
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
            reason=safe_reason,
            seed=seed,
            scenario=scenario_name,
            backend_sha=safe_backend_sha,
            planner_mode=planner_mode,
            steps_executed=actions_executed,
            pick_attempts=pick_attempts,
            final_verify=last_verify_summary,
            final_observation=_compact_observation(current_obs),
            trace_path=trace_str,
            fault_source=safe_fault_source,
            events=tuple(events),
        )

    # 1. Discover dynamic tool registry and filter planner-facing motion tools.
    try:
        all_specs = plugin.list_tools()
    except Exception:  # noqa: BLE001
        events.append({**_base_event("error", 0), "error": {"code": "BACKEND_UNAVAILABLE", "retryable": False}})
        return _finish(False, "backend_unavailable")

    allowed_by_name: dict[str, ToolSpec] = {
        spec.name: spec for spec in all_specs if spec.name in limits.allowed_motion_tools
    }
    allowed_tuple = tuple(allowed_by_name[name] for name in sorted(allowed_by_name))

    # 2. Initial observe + independent verify.
    obs_res, obs_exc = _safe_invoke(plugin, "observe", {})
    if obs_exc is not None or obs_res is None:
        events.append({**_base_event("initial_observe", 0), "status": "failed", "error": {"code": "BACKEND_UNAVAILABLE", "retryable": False}})
        return _finish(False, "backend_unavailable")
    current_obs = _extract_observation(obs_res)
    if current_obs is None:
        events.append({
            **_base_event("initial_observe", 0),
            "action_id": _sanitize_code(obs_res.action_id, "unknown"),
            "status": _sanitize_code(obs_res.status, "failed"),
            "error": _safe_error_dict(obs_res.error) or {"code": "INVALID_OBSERVATION", "retryable": False},
        })
        return _finish(False, "backend_unavailable")

    ver_res, ver_exc = _safe_invoke(plugin, "verify", {"predicate": goal.predicate})
    if ver_exc is not None or ver_res is None:
        events.append({**_base_event("initial_verify", 0), "status": "failed", "error": {"code": "BACKEND_UNAVAILABLE", "retryable": False}})
        return _finish(False, "backend_unavailable")
    goal_met, last_verify_summary = _evaluate_verify(ver_res, current_obs)
    events.append({
        **_base_event("initial_check", 0),
        "action_id": _sanitize_code(ver_res.action_id, "unknown"),
        "observation": _compact_observation(current_obs),
        "verify": last_verify_summary,
    })
    if not ver_res.success:
        return _finish(False, "verify_failed")
    if goal_met:
        return _finish(True, "goal_satisfied")

    # 3. Main bounded step loop.
    while True:
        if _deadline_exceeded():
            return _finish(False, "timeout_exceeded")
        if actions_executed >= limits.max_actions:
            return _finish(False, "action_budget_exhausted")

        step_num = actions_executed + 1
        repair_code: str | None = None
        decision: Decision | None = None
        validated_call: ToolCall | None = None
        planning_ms = 0.0
        max_attempts = 1 + (limits.max_format_repairs if planner_mode != "deterministic" else 0)

        for _ in range(max_attempts):
            if _deadline_exceeded():
                return _finish(False, "timeout_exceeded")

            ctx = StepContext(
                instruction=goal.instruction,
                goal=goal,
                allowed_tools=allowed_tuple,
                observation=current_obs,
                last_step=last_step_summary,
                step_index=step_num,
                remaining_actions=limits.max_actions - actions_executed,
                remaining_pick_attempts=max(0, limits.max_pick_attempts - pick_attempts),
                format_repair_error=repair_code,
            )
            t0 = time.monotonic()
            try:
                decision = planner.choose(ctx)
            except FrameUnavailableError:
                planning_ms += (time.monotonic() - t0) * 1000.0
                events.append({
                    **_base_event("step", step_num),
                    "planning_ms": round(planning_ms, 2),
                    "execution_ms": 0.0,
                    "status": "failed",
                    "error": {"code": "FRAME_UNAVAILABLE", "retryable": False},
                    "reason": "frame_unavailable",
                })
                return _finish(False, "frame_unavailable")
            except PlannerTransportError:
                planning_ms += (time.monotonic() - t0) * 1000.0
                events.append({
                    **_base_event("step", step_num),
                    "planning_ms": round(planning_ms, 2),
                    "execution_ms": 0.0,
                    "status": "failed",
                    "error": {"code": "VLM_TRANSPORT_ERROR", "retryable": True},
                    "reason": "vlm_transport_error",
                })
                return _finish(False, "vlm_transport_error")
            except Exception:  # noqa: BLE001
                planning_ms += (time.monotonic() - t0) * 1000.0
                repair_code = "INVALID_DECISION_FORMAT"
                decision = None
                continue
            planning_ms += (time.monotonic() - t0) * 1000.0

            if _deadline_exceeded():
                events.append({
                    **_base_event("step", step_num),
                    "planning_ms": round(planning_ms, 2),
                    "execution_ms": 0.0,
                    "status": "timeout_before_dispatch",
                    "reason": "timeout_exceeded",
                })
                return _finish(False, "timeout_exceeded")

            if decision.type == "stop":
                stop_reason = _sanitize_code(decision.reason, "planner_stopped")
                events.append({
                    **_base_event("step", step_num),
                    "decision": {"type": "stop", "reason": stop_reason},
                    "planning_ms": round(planning_ms, 2),
                    "execution_ms": 0.0,
                    "status": "stopped",
                    "reason": stop_reason,
                })
                return _finish(False, stop_reason)

            call = decision.as_tool_call()
            try:
                validate_tool_call(call, allowed_by_name)
            except ToolValidationError as exc:
                repair_code = _sanitize_code(exc.code, "INVALID_ARGUMENTS")
                validated_call = None
                continue

            precond_err = _validate_state_preconditions(call, goal, current_obs)
            if precond_err is not None:
                repair_code = precond_err
                validated_call = None
                continue

            validated_call = call
            break

        if validated_call is None:
            if repair_code == "UNKNOWN_OR_DISALLOWED_TOOL":
                reason = "unknown_tool"
            elif repair_code in {
                "GRIPPER_OCCUPIED",
                "GRIPPER_EMPTY",
                "TARGET_NOT_IN_SCENE",
                "TARGET_MISMATCH",
                "HELD_OBJECT_MISMATCH",
                "DESTINATION_MISMATCH",
                "INVALID_GRIPPER_STATE",
                "MISSING_OBSERVATION_FIELDS",
                "INVALID_OBSERVATION_OBJECTS",
            }:
                reason = "invalid_state_precondition"
            else:
                reason = "invalid_arguments"
            rejected_tool = _sanitize_code(decision.tool, "invalid") if (decision and decision.tool) else None
            events.append({
                **_base_event("step", step_num),
                "rejected_tool": rejected_tool,
                "planning_ms": round(planning_ms, 2),
                "execution_ms": 0.0,
                "status": "rejected",
                "error": {"code": _sanitize_code(repair_code, "INVALID_DECISION"), "retryable": False},
                "reason": reason,
            })
            return _finish(False, reason)

        # Re-check deadline immediately before motion dispatch.
        if _deadline_exceeded():
            events.append({
                **_base_event("step", step_num),
                "tool_call": validated_call.to_dict(),
                "planning_ms": round(planning_ms, 2),
                "execution_ms": 0.0,
                "status": "timeout_before_dispatch",
                "reason": "timeout_exceeded",
            })
            return _finish(False, "timeout_exceeded")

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

        # Always refresh world state via fresh observe after every action (even on exception).
        obs_after, obs_after_exc = _safe_invoke(plugin, "observe", {})
        fresh_obs = _extract_observation(obs_after) if (obs_after and obs_after_exc is None) else None
        if fresh_obs is None:
            events.append({
                **_base_event("step", step_num),
                "action_id": _sanitize_code(act_res.action_id, "unknown") if act_res else None,
                "tool_call": validated_call.to_dict(),
                "status": _sanitize_code(act_res.status, "failed") if act_res else "failed",
                "error": _safe_error_dict(act_res.error) if act_res else {"code": "BACKEND_EXCEPTION", "retryable": False},
                "planning_ms": round(planning_ms, 2),
                "execution_ms": round(exec_ms, 2),
                "post_observe_error": "BACKEND_UNAVAILABLE",
            })
            return _finish(False, "backend_unavailable")
        current_obs = fresh_obs

        # Independent verify after fresh observe (also after ambiguous action exception).
        ver_after, ver_after_exc = _safe_invoke(plugin, "verify", {"predicate": goal.predicate})
        if ver_after_exc is not None or ver_after is None:
            events.append({
                **_base_event("step", step_num),
                "action_id": _sanitize_code(act_res.action_id, "unknown") if act_res else None,
                "tool_call": validated_call.to_dict(),
                "status": _sanitize_code(act_res.status, "failed") if act_res else "failed",
                "planning_ms": round(planning_ms, 2),
                "execution_ms": round(exec_ms, 2),
                "observation": _compact_observation(current_obs),
                "post_verify_error": "BACKEND_UNAVAILABLE",
            })
            return _finish(False, "backend_unavailable")

        goal_met, last_verify_summary = _evaluate_verify(ver_after, current_obs)

        if act_exc is not None or act_res is None:
            events.append({
                **_base_event("step", step_num),
                "tool_call": validated_call.to_dict(),
                "status": "failed",
                "error": {"code": "BACKEND_EXCEPTION", "retryable": False},
                "planning_ms": round(planning_ms, 2),
                "execution_ms": round(exec_ms, 2),
                "observation": _compact_observation(current_obs),
                "verify": last_verify_summary,
            })
            if not ver_after.success:
                return _finish(False, "verify_failed")
            if goal_met:
                return _finish(True, "goal_satisfied")
            return _finish(False, "action_execution_error")

        err_dict = _safe_error_dict(act_res.error)
        step_event = {
            **_base_event("step", step_num),
            "action_id": _sanitize_code(act_res.action_id, "unknown"),
            "tool_call": validated_call.to_dict(),
            "status": _sanitize_code(act_res.status, "failed"),
            "error": err_dict,
            "planning_ms": round(planning_ms, 2),
            "execution_ms": round(exec_ms, 2),
            "observation": _compact_observation(current_obs),
            "verify": last_verify_summary,
        }
        events.append(step_event)
        last_step_summary = {
            "step": step_num,
            "action_id": _sanitize_code(act_res.action_id, "unknown"),
            "tool_call": validated_call.to_dict(),
            "status": _sanitize_code(act_res.status, "failed"),
            "error": err_dict,
            "verify_satisfied": goal_met,
        }

        if not ver_after.success:
            return _finish(False, "verify_failed")

        # Success on the final allowed action still counts as success.
        if goal_met:
            return _finish(True, "goal_satisfied")

        # Stop immediately on structured non-retryable action failure.
        if not act_res.success and (act_res.error is None or not act_res.error.retryable):
            return _finish(False, "non_retryable_action_error")
