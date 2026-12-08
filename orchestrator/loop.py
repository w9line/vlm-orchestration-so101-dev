"""Full bounded agent loop aligned with Miro flowchart:
tools + observe -> resolve/verify -> plan -> (select -> validate -> act -> observe -> verify -> analyze/replan) -> report.
"""
from __future__ import annotations

import json
import math
import re
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from .contracts import (
    Decision,
    ErrorInfo,
    ExecutionPlan,
    FailureAnalysis,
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
    ToolValidationError,
)
from .failure_analysis import (
    analyze_failure,
    build_final_report,
    build_plan,
    extract_goal_target_and_destination,
)
from .tool_catalog import ToolCatalog

_SAFE_CODE_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_ALLOWED_FAULT_SOURCES = frozenset({"injected_adapter_fault", "natural_backend_fault"})


_PRIVATE_TRACE_RE = re.compile(r"(?:\bsk-[a-z0-9_-]+|\bdata:image/)", re.IGNORECASE)


def _safe_trace_value(value: Any) -> Any:
    """Remove private-looking strings and non-JSON numbers from projected events."""
    if isinstance(value, str):
        return "[redacted]" if _PRIVATE_TRACE_RE.search(value) else value
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _safe_trace_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_trace_value(item) for item in value]
    return value


def _sanitize_code(value: Any, default: str = "UNSPECIFIED") -> str:
    if isinstance(value, str) and _SAFE_CODE_RE.fullmatch(value) and not _PRIVATE_TRACE_RE.search(value):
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
        "sim_time_s": _safe_trace_value(obs.get("sim_time_s")) if isinstance(obs.get("sim_time_s"), (int, float)) else None,
        "gripper": _sanitize_code(obs.get("gripper"), "missing") if "gripper" in obs else None,
        "held_object_id": _sanitize_code(held_raw, "unknown_obj") if isinstance(held_raw, str) else None,
        "objects": objects_summary,
    }


def _extract_observation(result: ToolResult) -> dict[str, Any] | None:
    if not result.success:
        return None
    for state in (result.output, result.state_after):
        if isinstance(state, dict) and isinstance(state.get("objects"), list):
            return state
    return None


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


def _evaluate_verify(verify_result: ToolResult, observation: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Check outer ToolResult.success, inner output.success, status=='satisfied', and confirmed release."""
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
            fh.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")


def _plan_matches_observation(plan: ExecutionPlan, observation: dict[str, Any], goal: Goal) -> bool:
    """Detect whether external scene changes invalidated the first step of the current plan."""
    if not plan.steps:
        return False
    next_step = plan.steps[0]
    held_id = observation.get("held_object_id")
    target, _ = extract_goal_target_and_destination(goal)
    if next_step.action == "pick":
        return held_id is None
    if next_step.action == "place":
        return held_id == target
    if next_step.action == "release":
        return held_id is not None and held_id != target
    return False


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
    on_event: Callable[[dict[str, Any]], None] | None = None,
    on_phase: Callable[[dict[str, Any]], None] | None = None,
) -> RunResult:
    """Execute one bounded observe -> plan -> validate -> act -> observe -> verify -> replan episode."""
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
    obs_seq = 0
    last_step_summary: dict[str, Any] | None = None
    last_verify_summary: dict[str, Any] | None = None
    last_failure_analysis: FailureAnalysis | None = None
    current_obs: dict[str, Any] | None = None
    active_plan: ExecutionPlan | None = None
    steps_taken_log: list[str] = []
    recovery_log: list[str] = []

    def _deadline_exceeded() -> bool:
        return (time.monotonic() - start_monotonic) >= limits.timeout_s

    def _emit(event: dict[str, Any]) -> None:
        event = _safe_trace_value(event)
        events.append(event)
        if on_event is not None:
            try:
                on_event(dict(event))
            except Exception:  # noqa: BLE001
                pass

    def _phase(phase: str, step: int = 0, **extra: Any) -> None:
        if on_phase is not None:
            try:
                on_phase(_safe_trace_value({"run_id": run_id, "event_type": "phase", "phase": phase, "step": step, **extra}))
            except Exception:  # noqa: BLE001
                pass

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
        nonlocal active_plan
        safe_reason = _sanitize_code(reason, "stopped")
        if active_plan is not None:
            active_plan = ExecutionPlan(
                version=active_plan.version,
                goal_summary=_safe_trace_value(active_plan.goal_summary),
                steps=tuple(
                    replace(step, target_object=_safe_trace_value(step.target_object),
                            destination=_safe_trace_value(step.destination), rationale=_safe_trace_value(step.rationale))
                    for step in active_plan.steps
                ),
                status="completed" if success else "aborted",
                note=safe_reason,
            )
        final_report = build_final_report(
            success=success,
            reason=safe_reason,
            goal=goal,
            steps_taken=steps_taken_log,
            recovery_events=recovery_log,
            last_failure=last_failure_analysis,
        )
        final_report = replace(final_report, explanation=_safe_trace_value(final_report.explanation))
        final_event = {
            **_base_event("final", actions_executed),
            "success": success,
            "reason": safe_reason,
            "steps_executed": actions_executed,
            "pick_attempts": pick_attempts,
            "obs_seq": obs_seq,
            "plan": active_plan.to_dict() if active_plan else None,
            "verify": last_verify_summary,
            "observation": _compact_observation(current_obs),
            "final_report": final_report.to_dict(),
            "elapsed_ms": round((time.monotonic() - start_monotonic) * 1000.0, 2),
        }
        _emit(final_event)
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
            plan=active_plan,
            final_report=final_report,
        )

    # 1. Dynamic tool discovery ("ручка плагина отдаёт описание доступных тулов").
    _phase("tool_catalog", 0, detail="Чтение доступных инструментов (list_tools)")
    try:
        catalog = ToolCatalog.from_plugin(plugin, allowed_motion_tools=limits.allowed_motion_tools)
    except Exception:  # noqa: BLE001
        _emit({**_base_event("error", 0), "error": {"code": "BACKEND_UNAVAILABLE", "retryable": False}})
        return _finish(False, "backend_unavailable")

    if not catalog.has_required_loop_tools():
        _emit({**_base_event("error", 0), "error": {"code": "MISSING_REQUIRED_TOOLS", "retryable": False}})
        return _finish(False, "backend_unavailable")

    allowed_tuple = catalog.sorted_motion_specs()
    _emit({**_base_event("tool_catalog", 0), "catalog": catalog.summary_for_trace()})

    # 2. Check goal grounding completeness (never let blank target_object slip into motion!).
    goal_target, goal_destination = extract_goal_target_and_destination(goal)
    if goal_target is None or goal_destination is None:
        _emit({**_base_event("goal_check", 0), "status": "stopped", "reason": "ambiguous_goal"})
        return _finish(False, "ambiguous_goal")

    # 3. Initial observe + independent verify.
    _phase("observing", 0, detail="Чтение начального состояния сцены (observe)")
    obs_res, obs_exc = _safe_invoke(plugin, "observe", {})
    if obs_exc is not None or obs_res is None:
        _emit({**_base_event("initial_observe", 0), "status": "failed", "error": {"code": "BACKEND_UNAVAILABLE", "retryable": False}})
        return _finish(False, "backend_unavailable")
    current_obs = _extract_observation(obs_res)
    if current_obs is None:
        _emit({
            **_base_event("initial_observe", 0),
            "action_id": _sanitize_code(obs_res.action_id, "unknown"),
            "status": _sanitize_code(obs_res.status, "failed"),
            "error": _safe_error_dict(obs_res.error) or {"code": "INVALID_OBSERVATION", "retryable": False},
        })
        return _finish(False, "backend_unavailable")
    obs_seq = 1

    _phase("initial_verify", 0, detail="Независимая проверка цели до планирования (verify)", obs_seq=obs_seq)
    ver_res, ver_exc = _safe_invoke(plugin, "verify", {"predicate": goal.predicate})
    if ver_exc is not None or ver_res is None:
        _emit({**_base_event("initial_verify", 0), "status": "failed", "error": {"code": "BACKEND_UNAVAILABLE", "retryable": False}})
        return _finish(False, "backend_unavailable")
    goal_met, last_verify_summary = _evaluate_verify(ver_res, current_obs)
    _emit({
        **_base_event("initial_check", 0),
        "obs_seq": obs_seq,
        "action_id": _sanitize_code(ver_res.action_id, "unknown"),
        "observation": _compact_observation(current_obs),
        "verify": last_verify_summary,
    })
    if not ver_res.success:
        return _finish(False, "verify_failed")
    if goal_met:
        return _finish(True, "goal_satisfied")

    # 4. Initial plan synthesis ("Анализирует задачу и составляет план").
    active_plan = build_plan(goal, current_obs, catalog, version=1, status="active")
    _emit({**_base_event("plan_created", 0), "obs_seq": obs_seq, "plan": active_plan.to_dict()})

    # 5. Main bounded step loop.
    while True:
        if _deadline_exceeded():
            return _finish(False, "timeout_exceeded")
        if actions_executed >= limits.max_actions:
            return _finish(False, "action_budget_exhausted")

        step_num = actions_executed + 1
        input_obs_seq = obs_seq
        input_sim_time_s = (
            float(current_obs["sim_time_s"])
            if isinstance(current_obs.get("sim_time_s"), (int, float))
            else None
        )

        # Replan if a recoverable failure happened or external state drifted away from the current plan.
        if active_plan is not None and (last_failure_analysis is not None or not _plan_matches_observation(active_plan, current_obs, goal)):
            if active_plan.status != "aborted":
                note = (
                    last_failure_analysis.recommended_action
                    if last_failure_analysis is not None
                    else "state_drift_replan"
                )
                active_plan = build_plan(
                    goal,
                    current_obs,
                    catalog,
                    version=active_plan.version + 1,
                    status="replanned",
                    note=note,
                )
                _emit({
                    **_base_event("plan_updated", step_num),
                    "obs_seq": input_obs_seq,
                    "plan": active_plan.to_dict(),
                })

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
                obs_seq=input_obs_seq,
                plan=active_plan,
                failure_analysis=last_failure_analysis,
                remaining_timeout_s=max(0.001, limits.timeout_s - (time.monotonic() - start_monotonic)),
            )
            _phase(
                "planning",
                step_num,
                planner_mode=planner_mode,
                obs_seq=input_obs_seq,
                detail=f"Шаг {step_num}: планировщик ({planner_mode}) выбирает действие по obs_seq={input_obs_seq}",
            )
            t0 = time.monotonic()
            try:
                decision = planner.choose(ctx)
            except FrameUnavailableError:
                planning_ms += (time.monotonic() - t0) * 1000.0
                _emit({
                    **_base_event("step", step_num),
                    "input_obs_seq": input_obs_seq,
                    "planning_ms": round(planning_ms, 2),
                    "execution_ms": 0.0,
                    "status": "failed",
                    "error": {"code": "FRAME_UNAVAILABLE", "retryable": False},
                    "reason": "frame_unavailable",
                })
                return _finish(False, "frame_unavailable")
            except PlannerTransportError:
                planning_ms += (time.monotonic() - t0) * 1000.0
                _emit({
                    **_base_event("step", step_num),
                    "input_obs_seq": input_obs_seq,
                    "planning_ms": round(planning_ms, 2),
                    "execution_ms": 0.0,
                    "status": "failed",
                    "error": {"code": "VLM_TRANSPORT_ERROR", "retryable": True},
                    "reason": "vlm_transport_error",
                })
                return _finish(False, "vlm_transport_error")
            except Exception:  # noqa: BLE001
                planning_ms += (time.monotonic() - t0) * 1000.0
                if _deadline_exceeded():
                    return _finish(False, "timeout_exceeded")
                repair_code = "INVALID_DECISION_FORMAT"
                decision = None
                continue
            planning_ms += (time.monotonic() - t0) * 1000.0

            if _deadline_exceeded():
                _emit({
                    **_base_event("step", step_num),
                    "input_obs_seq": input_obs_seq,
                    "planning_ms": round(planning_ms, 2),
                    "execution_ms": 0.0,
                    "status": "timeout_before_dispatch",
                    "reason": "timeout_exceeded",
                })
                return _finish(False, "timeout_exceeded")

            if decision.type == "stop":
                stop_reason = _sanitize_code(decision.reason, "planner_stopped")
                _emit({
                    **_base_event("step", step_num),
                    "input_obs_seq": input_obs_seq,
                    "decision": {"type": "stop", "reason": stop_reason},
                    "planning_ms": round(planning_ms, 2),
                    "execution_ms": 0.0,
                    "status": "stopped",
                    "reason": stop_reason,
                })
                return _finish(False, stop_reason)

            call = decision.as_tool_call()
            _phase(
                "validating",
                step_num,
                tool_call=call.to_dict(),
                detail=f"Шаг {step_num}: валидация схемы и инвариантов для {call.tool}",
            )
            try:
                catalog.validate_motion_call(call)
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
                "GOAL_UNGROUNDED",
                "RELEASE_TARGET_FORBIDDEN",
            }:
                reason = "invalid_state_precondition"
            else:
                reason = "invalid_arguments"
            rejected_tool = _sanitize_code(decision.tool, "invalid") if (decision and decision.tool) else None
            _emit({
                **_base_event("step", step_num),
                "input_obs_seq": input_obs_seq,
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
            _emit({
                **_base_event("step", step_num),
                "input_obs_seq": input_obs_seq,
                "tool_call": validated_call.to_dict(),
                "planning_ms": round(planning_ms, 2),
                "execution_ms": 0.0,
                "status": "timeout_before_dispatch",
                "reason": "timeout_exceeded",
            })
            return _finish(False, "timeout_exceeded")

        # Check pick-specific budget BEFORE dispatch.
        if validated_call.tool == "pick" and pick_attempts >= limits.max_pick_attempts:
            _emit({
                **_base_event("step", step_num),
                "input_obs_seq": input_obs_seq,
                "tool_call": validated_call.to_dict(),
                "planning_ms": round(planning_ms, 2),
                "execution_ms": 0.0,
                "status": "blocked_budget",
                "reason": "pick_budget_exhausted",
            })
            return _finish(False, "pick_budget_exhausted")

        # Execute validated tool call.
        _phase(
            "executing",
            step_num,
            tool_call=validated_call.to_dict(),
            obs_seq=input_obs_seq,
            detail=f"Шаг {step_num}: физическое выполнение {validated_call.tool} в симуляторе",
        )
        t_exec = time.monotonic()
        act_res, act_exc = _safe_invoke(plugin, validated_call.tool, validated_call.arguments)
        exec_ms = (time.monotonic() - t_exec) * 1000.0

        actions_executed += 1
        if validated_call.tool == "pick":
            pick_attempts += 1

        safe_status = _sanitize_code(act_res.status, "failed") if act_res else "failed"
        action_summary = f"{step_num}:{validated_call.tool}"
        steps_taken_log.append(f"{action_summary}({safe_status})" if act_res else f"{action_summary}->exception")

        # Always refresh world state via fresh observe after every action (even on exception).
        _phase("post_observe", step_num, tool_call=validated_call.to_dict(), detail=f"Шаг {step_num}: свежее observe() после действия")
        obs_after, obs_after_exc = _safe_invoke(plugin, "observe", {})
        fresh_obs = _extract_observation(obs_after) if (obs_after and obs_after_exc is None) else None
        if fresh_obs is None:
            _emit({
                **_base_event("step", step_num),
                "input_obs_seq": input_obs_seq,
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
        obs_seq += 1
        output_obs_seq = obs_seq

        # Independent verify after fresh observe (also after ambiguous action exception).
        _phase("post_verify", step_num, obs_seq=output_obs_seq, detail=f"Шаг {step_num}: независимая проверка verify() по obs_seq={output_obs_seq}")
        ver_after, ver_after_exc = _safe_invoke(plugin, "verify", {"predicate": goal.predicate})
        if ver_after_exc is not None or ver_after is None:
            _emit({
                **_base_event("step", step_num),
                "input_obs_seq": input_obs_seq,
                "output_obs_seq": output_obs_seq,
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
            _emit({
                **_base_event("step", step_num),
                "input_obs_seq": input_obs_seq,
                "input_sim_time_s": input_sim_time_s,
                "output_obs_seq": output_obs_seq,
                "plan_version": active_plan.version if active_plan else None,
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
        failure_diag: FailureAnalysis | None = None
        if not act_res.success:
            _phase("analyzing", step_num, tool_call=validated_call.to_dict(), detail=f"Шаг {step_num}: анализ сбоя (FailureAnalyzer)")
            failure_diag = analyze_failure(
                act_res.error,
                validated_call,
                current_obs,
                goal=goal,
                catalog=catalog,
                remaining_actions=limits.max_actions - actions_executed,
                remaining_pick_attempts=max(0, limits.max_pick_attempts - pick_attempts),
            )
            last_failure_analysis = failure_diag
            recovery_log.append(
                f"step{step_num}:{_sanitize_code(failure_diag.error_code, 'ERROR')}->{_sanitize_code(failure_diag.recommended_action, 'replan')}"
            )
        else:
            last_failure_analysis = None
            # Advance active plan cleanly along the nominal path ("следующий шаг по плану").
            if active_plan is not None and active_plan.steps and active_plan.steps[0].action == validated_call.tool:
                active_plan = ExecutionPlan(
                    version=active_plan.version,
                    goal_summary=active_plan.goal_summary,
                    steps=active_plan.steps[1:],
                    status="active",
                    note=active_plan.note,
                )

        step_event = {
            **_base_event("step", step_num),
            "input_obs_seq": input_obs_seq,
            "input_sim_time_s": input_sim_time_s,
            "output_obs_seq": output_obs_seq,
            "plan_version": active_plan.version if active_plan else None,
            "action_id": _sanitize_code(act_res.action_id, "unknown"),
            "tool_call": validated_call.to_dict(),
            "status": safe_status,
            "error": err_dict,
            "failure_analysis": failure_diag.to_dict() if failure_diag else None,
            "planning_ms": round(planning_ms, 2),
            "execution_ms": round(exec_ms, 2),
            "observation": _compact_observation(current_obs),
            "verify": last_verify_summary,
        }
        _emit(step_event)
        last_step_summary = {
            "step": step_num,
            "action_id": _sanitize_code(act_res.action_id, "unknown"),
            "tool_call": validated_call.to_dict(),
            "status": safe_status,
            "error": err_dict,
            "failure_analysis": failure_diag.to_dict() if failure_diag else None,
            "verify_satisfied": goal_met,
        }

        if not ver_after.success:
            return _finish(False, "verify_failed")

        # Success on the final allowed action still counts as success.
        if goal_met:
            return _finish(True, "goal_satisfied")

        # Fatal failure diagnosed by FailureAnalyzer -> stop and explain cleanly.
        if failure_diag is not None and failure_diag.category == "fatal":
            if failure_diag.recommended_action == "stop_pick_budget_exhausted" and pick_attempts >= limits.max_pick_attempts:
                return _finish(False, "pick_budget_exhausted")
            if failure_diag.recommended_action in {
                "stop_budget_insufficient",
                "stop_action_budget_exhausted",
                "stop_pick_budget_exhausted",
            }:
                return _finish(False, "action_budget_exhausted")
            return _finish(False, "non_retryable_action_error")
