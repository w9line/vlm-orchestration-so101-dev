"""Single shared motion-execution core used by both `single` (`loop.py`) and `roles` (`workflow.py`) modes."""
from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from .contracts import (
    ErrorInfo,
    ExecutionPlan,
    FailureAnalysis,
    FinalReport,
    Goal,
    RobotPlugin,
    ToolCall,
    ToolResult,
    ToolValidationError,
)
from .failure_analysis import analyze_failure, extract_goal_target_and_destination
from .tool_catalog import ToolCatalog

_SAFE_CODE_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
ALLOWED_FAULT_SOURCES = frozenset({"injected_adapter_fault", "natural_backend_fault"})
_PRIVATE_TRACE_RE = re.compile(r"(?:\bsk-[a-z0-9_-]+|\bdata:image/)", re.IGNORECASE)

_STATE_PRECONDITION_CODES = frozenset(
    {
        "GRIPPER_OCCUPIED",
        "GRIPPER_EMPTY",
        "TARGET_NOT_IN_SCENE",
        "TARGET_MISMATCH",
        "HELD_OBJECT_MISMATCH",
        "DESTINATION_MISMATCH",
        "INVALID_GRIPPER_STATE",
        "MISSING_OBSERVATION_FIELDS",
        "INVALID_OBSERVATION_OBJECTS",
        "GOAL_UNGROUNDED",
        "RELEASE_TARGET_FORBIDDEN",
    }
)


def safe_trace_value(value: Any) -> Any:
    """Remove private-looking strings and non-JSON numbers from projected events."""
    if isinstance(value, str):
        return "[redacted]" if _PRIVATE_TRACE_RE.search(value) else value
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: safe_trace_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_trace_value(item) for item in value]
    return value


def sanitize_code(value: Any, default: str = "UNSPECIFIED") -> str:
    if isinstance(value, str) and _SAFE_CODE_RE.fullmatch(value) and not _PRIVATE_TRACE_RE.search(value):
        return value
    return default


def safe_error_dict(error: ErrorInfo | None) -> dict[str, Any] | None:
    """Serialize ToolResult.error using a strict allowlist (no raw message or arbitrary details)."""
    if error is None:
        return None
    out: dict[str, Any] = {
        "code": sanitize_code(error.code, "UNKNOWN_ERROR"),
        "retryable": bool(error.retryable),
    }
    if isinstance(error.details, dict):
        details_out: dict[str, Any] = {}
        fs = error.details.get("fault_source")
        if isinstance(fs, str) and fs in ALLOWED_FAULT_SOURCES:
            details_out["fault_source"] = fs
        if isinstance(error.details.get("synthetic_interface_fault"), bool):
            details_out["synthetic_interface_fault"] = error.details["synthetic_interface_fault"]
        if isinstance(error.details.get("attempt"), int) and not isinstance(error.details.get("attempt"), bool):
            details_out["attempt"] = error.details["attempt"]
        if details_out:
            out["details"] = details_out
    return out


def compact_observation(obs: dict[str, Any] | None) -> dict[str, Any] | None:
    """Strict allowlist projection of WorldState for JSONL logs (never stores images or secrets)."""
    if not isinstance(obs, dict):
        return None
    objects_summary = []
    for obj in obs.get("objects", ()):
        if isinstance(obj, dict):
            objects_summary.append(
                {
                    "id": sanitize_code(obj.get("id"), "unknown_obj"),
                    "color": sanitize_code(obj.get("color"), "unknown") if obj.get("color") is not None else None,
                    "kind": sanitize_code(obj.get("kind"), "unknown") if obj.get("kind") is not None else None,
                    "region": sanitize_code(obj.get("region"), "unknown") if obj.get("region") is not None else None,
                    "held": bool(obj.get("held", False)),
                    "stable": obj.get("stable") if isinstance(obj.get("stable"), bool) else None,
                }
            )
    held_raw = obs.get("held_object_id")
    return {
        "sim_time_s": safe_trace_value(obs.get("sim_time_s")) if isinstance(obs.get("sim_time_s"), (int, float)) else None,
        "gripper": sanitize_code(obs.get("gripper"), "missing") if "gripper" in obs else None,
        "held_object_id": sanitize_code(held_raw, "unknown_obj") if isinstance(held_raw, str) else None,
        "objects": objects_summary,
    }


def extract_observation(result: ToolResult) -> dict[str, Any] | None:
    if not result.success:
        return None
    for state in (result.output, result.state_after):
        if isinstance(state, dict) and isinstance(state.get("objects"), list):
            return state
    return None


def validate_state_preconditions(call: ToolCall, goal: Goal, observation: dict[str, Any]) -> str | None:
    """Enforce scene-state safety invariants before dispatching a motion tool to the plugin."""
    if "gripper" not in observation or "held_object_id" not in observation or "objects" not in observation:
        return "MISSING_OBSERVATION_FIELDS"

    gripper = observation["gripper"]
    held_id = observation["held_object_id"]
    objects = observation["objects"]
    if not isinstance(objects, (list, tuple)):
        return "INVALID_OBSERVATION_OBJECTS"
    object_ids = {obj.get("id") for obj in objects if isinstance(obj, dict) and isinstance(obj.get("id"), str)}

    goal_target, goal_destination = extract_goal_target_and_destination(goal)
    if goal_target is None or goal_destination is None:
        return "GOAL_UNGROUNDED"

    if call.tool == "pick":
        # Allow start on open/closed or oracle's initial half-open "unknown" ONLY when held_object_id is explicitly None.
        if held_id is not None or gripper == "holding":
            return "GRIPPER_OCCUPIED"
        if gripper not in {"open", "closed", "unknown"}:
            return "INVALID_GRIPPER_STATE"
        target = call.arguments.get("target")
        if target not in object_ids:
            return "TARGET_NOT_IN_SCENE"
        if target != goal_target:
            return "TARGET_MISMATCH"
        return None

    if call.tool == "place":
        if held_id is None or gripper != "holding":
            return "GRIPPER_EMPTY"
        if held_id != goal_target:
            return "HELD_OBJECT_MISMATCH"
        if call.arguments.get("destination") != goal_destination:
            return "DESTINATION_MISMATCH"
        return None

    if call.tool == "release":
        if held_id is None or gripper != "holding":
            return "GRIPPER_EMPTY"
        if held_id == goal_target:
            return "RELEASE_TARGET_FORBIDDEN"
        return None

    return None


def evaluate_verify(verify_result: ToolResult, observation: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Check outer ToolResult.success, inner output.success, status=='satisfied', and confirmed release."""
    outer_ok = bool(verify_result.success)
    output = verify_result.output if isinstance(verify_result.output, dict) else {}
    inner_ok = output.get("success") is True
    pred_status = sanitize_code(output.get("status", "unknown"), "unknown")

    has_fields = ("gripper" in observation) and ("held_object_id" in observation)
    gripper = observation.get("gripper")
    held_id = observation.get("held_object_id")
    gripper_released = bool(has_fields and held_id is None and gripper in {"open", "closed"})

    goal_met = outer_ok and inner_ok and pred_status == "satisfied" and gripper_released
    summary = {
        "action_id": sanitize_code(verify_result.action_id, "unknown"),
        "tool_success": outer_ok,
        "predicate_success": inner_ok,
        "status": pred_status,
        "gripper_released": gripper_released,
        "goal_satisfied": goal_met,
        "error": safe_error_dict(verify_result.error),
    }
    return goal_met, summary


def safe_invoke(plugin: RobotPlugin, name: str, arguments: dict[str, Any]) -> tuple[ToolResult | None, str | None]:
    try:
        return plugin.invoke_tool(name, arguments), None
    except Exception as exc:  # noqa: BLE001
        return None, sanitize_code(type(exc).__name__, "BACKEND_EXCEPTION")


def sanitize_plan(plan: ExecutionPlan | None, *, status: str | None = None, note: str | None = None) -> ExecutionPlan | None:
    if plan is None:
        return None
    return ExecutionPlan(
        version=plan.version,
        goal_summary=safe_trace_value(plan.goal_summary),
        steps=tuple(
            replace(
                step,
                target_object=safe_trace_value(step.target_object),
                destination=safe_trace_value(step.destination),
                rationale=safe_trace_value(step.rationale),
            )
            for step in plan.steps
        ),
        status=status if status is not None else plan.status,  # type: ignore[arg-type]
        note=note if note is not None else plan.note,
    )


def sanitize_final_report(report: FinalReport) -> FinalReport:
    return replace(
        report,
        headline=safe_trace_value(report.headline),
        explanation=safe_trace_value(report.explanation),
    )


def write_trace(trace_path: Path, events: list[dict[str, Any]]) -> None:
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with trace_path.open("w", encoding="utf-8", newline="\n") as fh:
        for event in events:
            fh.write(json.dumps(safe_trace_value(event), ensure_ascii=False, allow_nan=False) + "\n")


def validate_motion_candidate(
    call: ToolCall,
    goal: Goal,
    observation: dict[str, Any],
    catalog: ToolCatalog,
) -> tuple[ToolCall | None, str | None, str | None]:
    """Validate schema + scene preconditions for one candidate ToolCall; returns (call, repair_code, reason)."""
    try:
        catalog.validate_motion_call(call)
    except ToolValidationError as exc:
        code = sanitize_code(exc.code, "INVALID_ARGUMENTS")
        reason = "unknown_tool" if code == "UNKNOWN_OR_DISALLOWED_TOOL" else "invalid_arguments"
        return None, code, reason

    precond_err = validate_state_preconditions(call, goal, observation)
    if precond_err is not None:
        reason = (
            "invalid_state_precondition"
            if precond_err in _STATE_PRECONDITION_CODES
            else "invalid_arguments"
        )
        return None, precond_err, reason

    return call, None, None


@dataclass(frozen=True)
class MotionStepOutcome:
    """Result of executing one validated motion tool through the shared observe/verify/analyze path."""

    call: ToolCall
    terminal_reason: str | None
    terminal_success: bool
    action_invoked: bool
    pick_invoked: bool
    action_id: str | None
    plugin_success: bool
    status: str
    error_dict: dict[str, Any] | None
    execution_ms: float
    current_obs: dict[str, Any]
    output_obs_seq: int
    verify_success: bool
    verify_summary: dict[str, Any] | None
    goal_met: bool
    failure_analysis: FailureAnalysis | None
    step_log_entry: str | None
    recovery_log_entry: str | None
    step_event: dict[str, Any]


def execute_motion_step(
    *,
    plugin: RobotPlugin,
    catalog: ToolCatalog,
    goal: Goal,
    validated_call: ToolCall,
    current_obs: dict[str, Any],
    obs_seq: int,
    step_num: int,
    remaining_actions: int,
    remaining_pick_attempts: int,
    deadline_exceeded: Callable[[], bool],
    base_event: Callable[[str, int], dict[str, Any]],
    emit_event: Callable[[dict[str, Any]], None],
    emit_phase: Callable[..., None],
    planning_ms: float = 0.0,
    plan_version: int | None = None,
    extra_event_fields: dict[str, Any] | None = None,
    exception_verify_predicate: dict[str, Any] | None = None,
    subtask_goal_satisfies_mission: bool = True,
) -> MotionStepOutcome:
    """Execute one pre-validated motion call with deadline, fresh observe, verify, and FailureAnalyzer."""
    extra = dict(extra_event_fields or {})
    input_sim_time_s = (
        float(current_obs["sim_time_s"])
        if isinstance(current_obs.get("sim_time_s"), (int, float))
        else None
    )

    if deadline_exceeded():
        ev = {
            **base_event("step", step_num),
            **extra,
            "input_obs_seq": obs_seq,
            "tool_call": validated_call.to_dict(),
            "planning_ms": round(planning_ms, 2),
            "execution_ms": 0.0,
            "status": "timeout_before_dispatch",
            "reason": "timeout_exceeded",
        }
        emit_event(ev)
        return MotionStepOutcome(
            call=validated_call,
            terminal_reason="timeout_exceeded",
            terminal_success=False,
            action_invoked=False,
            pick_invoked=False,
            action_id=None,
            plugin_success=False,
            status="timeout_before_dispatch",
            error_dict=None,
            execution_ms=0.0,
            current_obs=current_obs,
            output_obs_seq=obs_seq,
            verify_success=False,
            verify_summary=None,
            goal_met=False,
            failure_analysis=None,
            step_log_entry=None,
            recovery_log_entry=None,
            step_event=ev,
        )

    if remaining_actions <= 0:
        ev = {
            **base_event("step", step_num),
            **extra,
            "input_obs_seq": obs_seq,
            "tool_call": validated_call.to_dict(),
            "planning_ms": round(planning_ms, 2),
            "execution_ms": 0.0,
            "status": "blocked_budget",
            "reason": "action_budget_exhausted",
        }
        emit_event(ev)
        return MotionStepOutcome(
            call=validated_call,
            terminal_reason="action_budget_exhausted",
            terminal_success=False,
            action_invoked=False,
            pick_invoked=False,
            action_id=None,
            plugin_success=False,
            status="blocked_budget",
            error_dict=None,
            execution_ms=0.0,
            current_obs=current_obs,
            output_obs_seq=obs_seq,
            verify_success=False,
            verify_summary=None,
            goal_met=False,
            failure_analysis=None,
            step_log_entry=None,
            recovery_log_entry=None,
            step_event=ev,
        )

    if validated_call.tool == "pick" and remaining_pick_attempts <= 0:
        ev = {
            **base_event("step", step_num),
            **extra,
            "input_obs_seq": obs_seq,
            "tool_call": validated_call.to_dict(),
            "planning_ms": round(planning_ms, 2),
            "execution_ms": 0.0,
            "status": "blocked_budget",
            "reason": "pick_budget_exhausted",
        }
        emit_event(ev)
        return MotionStepOutcome(
            call=validated_call,
            terminal_reason="pick_budget_exhausted",
            terminal_success=False,
            action_invoked=False,
            pick_invoked=False,
            action_id=None,
            plugin_success=False,
            status="blocked_budget",
            error_dict=None,
            execution_ms=0.0,
            current_obs=current_obs,
            output_obs_seq=obs_seq,
            verify_success=False,
            verify_summary=None,
            goal_met=False,
            failure_analysis=None,
            step_log_entry=None,
            recovery_log_entry=None,
            step_event=ev,
        )

    emit_phase(
        "executing",
        step_num,
        tool_call=validated_call.to_dict(),
        obs_seq=obs_seq,
        detail=f"Шаг {step_num}: физическое выполнение {validated_call.tool} в симуляторе",
    )
    t_exec = time.monotonic()
    act_res, act_exc = safe_invoke(plugin, validated_call.tool, validated_call.arguments)
    exec_ms = (time.monotonic() - t_exec) * 1000.0

    rem_actions_after = remaining_actions - 1
    pick_invoked = validated_call.tool == "pick"
    rem_picks_after = max(0, remaining_pick_attempts - (1 if pick_invoked else 0))

    safe_status = sanitize_code(act_res.status, "failed") if act_res else "failed"
    action_id = sanitize_code(act_res.action_id, "unknown") if act_res else None
    step_log = f"{step_num}:{validated_call.tool}({safe_status})" if act_res else f"{step_num}:{validated_call.tool}->exception"

    # Always refresh world state via fresh observe after every action (even on exception).
    emit_phase(
        "post_observe",
        step_num,
        tool_call=validated_call.to_dict(),
        detail=f"Шаг {step_num}: свежее observe() после действия",
    )
    obs_after, obs_after_exc = safe_invoke(plugin, "observe", {})
    fresh_obs = extract_observation(obs_after) if (obs_after and obs_after_exc is None) else None
    if fresh_obs is None:
        err = safe_error_dict(act_res.error) if act_res else {"code": "BACKEND_EXCEPTION", "retryable": False}
        ev = {
            **base_event("step", step_num),
            **extra,
            "input_obs_seq": obs_seq,
            "action_id": action_id,
            "tool_call": validated_call.to_dict(),
            "status": safe_status,
            "error": err,
            "planning_ms": round(planning_ms, 2),
            "execution_ms": round(exec_ms, 2),
            "post_observe_error": "BACKEND_UNAVAILABLE",
        }
        emit_event(ev)
        return MotionStepOutcome(
            call=validated_call,
            terminal_reason="backend_unavailable",
            terminal_success=False,
            action_invoked=True,
            pick_invoked=pick_invoked,
            action_id=action_id,
            plugin_success=False,
            status=safe_status,
            error_dict=err,
            execution_ms=exec_ms,
            current_obs=current_obs,
            output_obs_seq=obs_seq,
            verify_success=False,
            verify_summary=None,
            goal_met=False,
            failure_analysis=None,
            step_log_entry=step_log,
            recovery_log_entry=None,
            step_event=ev,
        )

    next_obs = fresh_obs
    output_obs_seq = obs_seq + 1

    verify_pred = (exception_verify_predicate or goal.predicate) if (act_exc is not None or act_res is None) else goal.predicate
    emit_phase(
        "post_verify",
        step_num,
        obs_seq=output_obs_seq,
        detail=f"Шаг {step_num}: независимая проверка verify() по obs_seq={output_obs_seq}",
    )
    ver_after, ver_after_exc = safe_invoke(plugin, "verify", {"predicate": verify_pred})
    if ver_after_exc is not None or ver_after is None:
        ev = {
            **base_event("step", step_num),
            **extra,
            "input_obs_seq": obs_seq,
            "output_obs_seq": output_obs_seq,
            "action_id": action_id,
            "tool_call": validated_call.to_dict(),
            "status": safe_status,
            "planning_ms": round(planning_ms, 2),
            "execution_ms": round(exec_ms, 2),
            "observation": compact_observation(next_obs),
            "post_verify_error": "BACKEND_UNAVAILABLE",
        }
        emit_event(ev)
        return MotionStepOutcome(
            call=validated_call,
            terminal_reason="backend_unavailable",
            terminal_success=False,
            action_invoked=True,
            pick_invoked=pick_invoked,
            action_id=action_id,
            plugin_success=False,
            status=safe_status,
            error_dict=None,
            execution_ms=exec_ms,
            current_obs=next_obs,
            output_obs_seq=output_obs_seq,
            verify_success=False,
            verify_summary=None,
            goal_met=False,
            failure_analysis=None,
            step_log_entry=step_log,
            recovery_log_entry=None,
            step_event=ev,
        )

    goal_met, verify_summary = evaluate_verify(ver_after, next_obs)

    if act_exc is not None or act_res is None:
        err = {"code": "BACKEND_EXCEPTION", "retryable": False}
        ev = {
            **base_event("step", step_num),
            **extra,
            "input_obs_seq": obs_seq,
            "input_sim_time_s": input_sim_time_s,
            "output_obs_seq": output_obs_seq,
            "plan_version": plan_version,
            "tool_call": validated_call.to_dict(),
            "status": "failed",
            "error": err,
            "planning_ms": round(planning_ms, 2),
            "execution_ms": round(exec_ms, 2),
            "observation": compact_observation(next_obs),
            "verify": verify_summary,
        }
        emit_event(ev)
        term_ok = bool(ver_after.success and goal_met)
        term_reason = "verify_failed" if not ver_after.success else ("goal_satisfied" if goal_met else "action_execution_error")
        return MotionStepOutcome(
            call=validated_call,
            terminal_reason=term_reason,
            terminal_success=term_ok,
            action_invoked=True,
            pick_invoked=pick_invoked,
            action_id=None,
            plugin_success=False,
            status="failed",
            error_dict=err,
            execution_ms=exec_ms,
            current_obs=next_obs,
            output_obs_seq=output_obs_seq,
            verify_success=bool(ver_after.success),
            verify_summary=verify_summary,
            goal_met=goal_met,
            failure_analysis=None,
            step_log_entry=step_log,
            recovery_log_entry=None,
            step_event=ev,
        )

    err_dict = safe_error_dict(act_res.error)
    failure_diag: FailureAnalysis | None = None
    recovery_entry: str | None = None
    if not act_res.success:
        emit_phase(
            "analyzing",
            step_num,
            tool_call=validated_call.to_dict(),
            detail=f"Шаг {step_num}: анализ сбоя (FailureAnalyzer)",
        )
        failure_diag = analyze_failure(
            act_res.error,
            validated_call,
            next_obs,
            goal=goal,
            catalog=catalog,
            remaining_actions=rem_actions_after,
            remaining_pick_attempts=rem_picks_after,
        )
        recovery_entry = (
            f"step{step_num}:{sanitize_code(failure_diag.error_code, 'ERROR')}"
            f"->{sanitize_code(failure_diag.recommended_action, 'replan')}"
        )

    step_event = {
        **base_event("step", step_num),
        **extra,
        "input_obs_seq": obs_seq,
        "input_sim_time_s": input_sim_time_s,
        "output_obs_seq": output_obs_seq,
        "plan_version": plan_version,
        "action_id": action_id,
        "tool_call": validated_call.to_dict(),
        "status": safe_status,
        "error": err_dict,
        "failure_analysis": failure_diag.to_dict() if failure_diag else None,
        "planning_ms": round(planning_ms, 2),
        "execution_ms": round(exec_ms, 2),
        "observation": compact_observation(next_obs),
        "verify": verify_summary,
    }
    emit_event(step_event)

    terminal_reason: str | None = None
    terminal_success = False
    if not ver_after.success:
        terminal_reason = "verify_failed"
    elif goal_met and subtask_goal_satisfies_mission:
        terminal_reason = "goal_satisfied"
        terminal_success = True
    elif failure_diag is not None and failure_diag.category == "fatal":
        if failure_diag.recommended_action == "stop_pick_budget_exhausted" and rem_picks_after <= 0:
            terminal_reason = "pick_budget_exhausted"
        elif failure_diag.recommended_action in {
            "stop_budget_insufficient",
            "stop_action_budget_exhausted",
            "stop_pick_budget_exhausted",
        }:
            terminal_reason = "action_budget_exhausted"
        else:
            terminal_reason = "non_retryable_action_error"

    return MotionStepOutcome(
        call=validated_call,
        terminal_reason=terminal_reason,
        terminal_success=terminal_success,
        action_invoked=True,
        pick_invoked=pick_invoked,
        action_id=action_id,
        plugin_success=bool(act_res.success),
        status=safe_status,
        error_dict=err_dict,
        execution_ms=exec_ms,
        current_obs=next_obs,
        output_obs_seq=output_obs_seq,
        verify_success=bool(ver_after.success),
        verify_summary=verify_summary,
        goal_met=goal_met,
        failure_analysis=failure_diag,
        step_log_entry=step_log,
        recovery_log_entry=recovery_entry,
        step_event=step_event,
    )
