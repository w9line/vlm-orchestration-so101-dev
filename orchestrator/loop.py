"""Full bounded agent loop aligned with Miro flowchart (single-role mode):
tools + observe -> resolve/verify -> plan -> (select -> validate -> act -> observe -> verify -> analyze/replan) -> report.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from ._step_executor import (
    ALLOWED_FAULT_SOURCES as _ALLOWED_FAULT_SOURCES,
    compact_observation as _compact_observation,
    evaluate_verify as _evaluate_verify,
    execute_motion_step,
    extract_observation as _extract_observation,
    safe_error_dict as _safe_error_dict,
    safe_invoke as _safe_invoke,
    safe_trace_value as _safe_trace_value,
    sanitize_code as _sanitize_code,
    sanitize_final_report as _sanitize_final_report,
    sanitize_plan as _sanitize_plan,
    validate_motion_candidate,
    validate_state_preconditions as _validate_state_preconditions,
    write_trace as _write_trace,
)
from .contracts import (
    Decision,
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
)
from .failure_analysis import (
    build_final_report,
    build_plan,
    extract_goal_target_and_destination,
)
from .tool_catalog import ToolCatalog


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
        sanitized = _safe_trace_value(event)
        events.append(sanitized)
        if on_event is not None:
            try:
                on_event(dict(sanitized))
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
        active_plan = _sanitize_plan(
            active_plan,
            status="completed" if success else "aborted",
            note=safe_reason,
        )
        final_report = _sanitize_final_report(
            build_final_report(
                success=success,
                reason=safe_reason,
                goal=goal,
                steps_taken=steps_taken_log,
                recovery_events=recovery_log,
                last_failure=last_failure_analysis,
            )
        )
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
        reject_reason = "invalid_arguments"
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
                reject_reason = "invalid_arguments"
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
            valid_call, cand_err, cand_reason = validate_motion_candidate(call, goal, current_obs, catalog)
            if valid_call is None:
                repair_code = cand_err
                reject_reason = cand_reason or "invalid_arguments"
                validated_call = None
                continue

            validated_call = valid_call
            break

        if validated_call is None:
            rejected_tool = _sanitize_code(decision.tool, "invalid") if (decision and decision.tool) else None
            _emit({
                **_base_event("step", step_num),
                "input_obs_seq": input_obs_seq,
                "rejected_tool": rejected_tool,
                "planning_ms": round(planning_ms, 2),
                "execution_ms": 0.0,
                "status": "rejected",
                "error": {"code": _sanitize_code(repair_code, "INVALID_DECISION"), "retryable": False},
                "reason": reject_reason,
            })
            return _finish(False, reject_reason)

        outcome = execute_motion_step(
            plugin=plugin,
            catalog=catalog,
            goal=goal,
            validated_call=validated_call,
            current_obs=current_obs,
            obs_seq=obs_seq,
            step_num=step_num,
            remaining_actions=limits.max_actions - actions_executed,
            remaining_pick_attempts=max(0, limits.max_pick_attempts - pick_attempts),
            deadline_exceeded=_deadline_exceeded,
            base_event=_base_event,
            emit_event=_emit,
            emit_phase=_phase,
            planning_ms=planning_ms,
            plan_version=active_plan.version if active_plan else None,
        )

        if outcome.action_invoked:
            actions_executed += 1
        if outcome.pick_invoked:
            pick_attempts += 1
        if outcome.step_log_entry:
            steps_taken_log.append(outcome.step_log_entry)
        if outcome.recovery_log_entry:
            recovery_log.append(outcome.recovery_log_entry)
        current_obs = outcome.current_obs
        obs_seq = outcome.output_obs_seq
        if outcome.verify_summary is not None:
            last_verify_summary = outcome.verify_summary

        if outcome.failure_analysis is not None:
            last_failure_analysis = outcome.failure_analysis
        elif outcome.plugin_success:
            last_failure_analysis = None
            if active_plan is not None and active_plan.steps and active_plan.steps[0].action == validated_call.tool:
                active_plan = ExecutionPlan(
                    version=active_plan.version,
                    goal_summary=active_plan.goal_summary,
                    steps=active_plan.steps[1:],
                    status="active",
                    note=active_plan.note,
                )

        if outcome.action_invoked and outcome.verify_summary is not None:
            last_step_summary = {
                "step": step_num,
                "action_id": outcome.action_id or "unknown",
                "tool_call": validated_call.to_dict(),
                "status": outcome.status,
                "error": outcome.error_dict,
                "failure_analysis": outcome.failure_analysis.to_dict() if outcome.failure_analysis else None,
                "verify_satisfied": outcome.goal_met,
            }

        if outcome.terminal_reason is not None:
            return _finish(outcome.terminal_success, outcome.terminal_reason)
