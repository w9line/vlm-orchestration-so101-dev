"""Two-loop six-role orchestrator controller reusing the shared `_step_executor` core."""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ._step_executor import (
    ALLOWED_FAULT_SOURCES,
    compact_observation,
    evaluate_verify,
    execute_motion_step,
    extract_observation,
    safe_error_dict,
    safe_invoke,
    safe_trace_value,
    sanitize_code,
    sanitize_final_report,
    sanitize_plan,
    validate_motion_candidate,
    write_trace,
)
from .contracts import (
    ExecutionPlan,
    FailureAnalysis,
    FrameUnavailableError,
    Goal,
    PlannerTransportError,
    PlanStep,
    RobotPlugin,
    RunResult,
    ToolCall,
)
from .failure_analysis import build_final_report
from .goal_resolver import build_mission_predicate, resolve_mission_from_observation
from .roles.contracts import (
    MissionAssessment,
    PlannedToolStep,
    RecoveryDecision,
    RoleDecider,
    RoleName,
    RoleRequest,
    RoleResult,
    RoleValidationError,
    StepAssessment,
    SubtaskAssessment,
    SubtaskSpec,
    TaskPlan,
    ToolPlan,
    WorkflowLimits,
)
from .roles.routing import VLMRoleClient
from .tool_catalog import ToolCatalog


def _goal_key(goal: Goal) -> tuple[str, str]:
    target = goal.target_object or ""
    region = str(goal.destination.get("region", "")) if isinstance(goal.destination, dict) else ""
    return target, region


def _object_in_goal_region(goal: Goal, observation: dict[str, Any]) -> bool:
    target, region = _goal_key(goal)
    if not target or not region:
        return False
    for obj in observation.get("objects", ()):
        if isinstance(obj, dict) and obj.get("id") == target:
            return (
                obj.get("region") == region
                and obj.get("stable") is True
                and not bool(obj.get("held", False))
            )
    return False


def _find_unsatisfied_goals(goals: tuple[Goal, ...] | list[Goal], observation: dict[str, Any]) -> list[Goal]:
    return [g for g in goals if not _object_in_goal_region(g, observation)]


def _check_step_postcondition(planned: PlannedToolStep, goal: Goal, observation: dict[str, Any]) -> bool:
    """Verify deterministic post-action scene invariant against the fresh observation."""
    target, _ = _goal_key(goal)
    held_id = observation.get("held_object_id")
    gripper = observation.get("gripper")
    if planned.expected_postcondition == "holding_target":
        return held_id == target and gripper == "holding"
    if planned.expected_postcondition == "object_in_region_released":
        return (
            _object_in_goal_region(goal, observation)
            and held_id is None
            and gripper in {"open", "closed"}
        )
    if planned.expected_postcondition == "gripper_released":
        return held_id is None and gripper in {"open", "closed"}
    return False


def _validate_task_plan_against_goals(
    expected_goals: list[Goal],
    task_plan: TaskPlan,
    observation: dict[str, Any],
) -> tuple[bool, str | None]:
    """Ensure Role 1 preserved exact user order, targets, and regions (no swap, drop, or substitution)."""
    if task_plan.status != "ok":
        return False, sanitize_code(task_plan.reason, "task_rejected")
    expected_pairs = [_goal_key(g) for g in expected_goals]
    planned_pairs = [(st.target_object, str(st.destination.get("region", ""))) for st in task_plan.subtasks]
    if planned_pairs != expected_pairs:
        return False, "task_plan_mismatch"
    live_ids = {
        obj.get("id")
        for obj in observation.get("objects", ())
        if isinstance(obj, dict) and isinstance(obj.get("id"), str)
    }
    if any(target not in live_ids for target, _ in planned_pairs):
        return False, "target_not_found"
    return True, None


@dataclass
class WorkflowState:
    """Single source of truth for the nested six-role episode in Python."""

    run_id: str
    instruction: str
    mission_goals: tuple[Goal, ...]
    mission_predicate: dict[str, Any]
    current_obs: dict[str, Any]
    obs_seq: int = 1
    task_plan_version: int = 0
    tool_plan_version: int = 0
    active_task_plan: TaskPlan | None = None
    confirmed_keys: list[tuple[str, str]] = field(default_factory=list)
    actions_executed: int = 0
    pick_attempts_by_goal: dict[tuple[str, str], int] = field(default_factory=dict)
    tool_replans_by_goal: dict[tuple[str, str], int] = field(default_factory=dict)
    role_calls_used: int = 0
    task_replans_used: int = 0
    uncertain_rechecks_used: int = 0
    steps_taken_log: list[str] = field(default_factory=list)
    recovery_log: list[str] = field(default_factory=list)
    last_verify_summary: dict[str, Any] | None = None
    last_failure_analysis: FailureAnalysis | None = None
    last_transport_detail: str | None = None


def run_workflow(
    instruction: str,
    decider: RoleDecider,
    plugin: RobotPlugin,
    *,
    limits: WorkflowLimits | None = None,
    seed: int = 0,
    scenario: str = "tabletop",
    backend_sha: str = "unknown",
    fault_source: str | None = None,
    trace_path: str | Path | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    on_phase: Callable[[dict[str, Any]], None] | None = None,
) -> RunResult:
    """Execute the nested two-loop six-role orchestrator over a RobotPlugin."""
    limits = limits or WorkflowLimits()
    run_id = uuid.uuid4().hex[:12]
    scenario_name = sanitize_code(scenario, "tabletop")
    decider_mode = sanitize_code(getattr(decider, "mode", "unknown"), "unknown")
    safe_backend_sha = sanitize_code(backend_sha, "unknown")
    safe_fault_source = fault_source if fault_source in ALLOWED_FAULT_SOURCES else None
    start_monotonic = time.monotonic()
    events: list[dict[str, Any]] = []
    state: WorkflowState | None = None

    def _deadline_exceeded() -> bool:
        return (time.monotonic() - start_monotonic) >= limits.timeout_s

    def _remaining_timeout() -> float:
        return max(0.001, limits.timeout_s - (time.monotonic() - start_monotonic))

    def _emit(event: dict[str, Any]) -> None:
        sanitized = safe_trace_value(event)
        events.append(sanitized)
        if on_event is not None:
            try:
                on_event(dict(sanitized))
            except Exception:  # noqa: BLE001
                pass

    def _phase(phase: str, step: int = 0, **extra: Any) -> None:
        if on_phase is not None:
            try:
                on_phase(
                    safe_trace_value(
                        {"run_id": run_id, "event_type": "phase", "phase": phase, "step": step, **extra}
                    )
                )
            except Exception:  # noqa: BLE001
                pass

    def _base_event(event_type: str, step: int) -> dict[str, Any]:
        return {
            "run_id": run_id,
            "event_type": event_type,
            "seed": int(seed),
            "scenario": scenario_name,
            "backend_sha": safe_backend_sha,
            "planner_mode": decider_mode,
            "fault_source": safe_fault_source,
            "step": step,
        }

    def _finish(success: bool, reason: str, report_goal: Goal | None = None) -> RunResult:
        safe_reason = sanitize_code(reason, "stopped")
        steps_exec = state.actions_executed if state is not None else 0
        total_picks = sum(state.pick_attempts_by_goal.values()) if state is not None else 0
        obs_seq_val = state.obs_seq if state is not None else 0
        obs_val = state.current_obs if state is not None else None
        ver_val = state.last_verify_summary if state is not None else None
        logs = state.steps_taken_log if state is not None else []
        rec_logs = state.recovery_log if state is not None else []
        last_fail = state.last_failure_analysis if state is not None else None

        fallback_goal = report_goal or (
            state.mission_goals[0]
            if (state is not None and state.mission_goals)
            else Goal(
                instruction=instruction or "ungrounded",
                predicate={"predicate": "gripper_empty"},
                target_object="target",
                destination={"kind": "region", "region": "unknown"},
                scenario=scenario_name,
            )
        )
        final_report = sanitize_final_report(
            build_final_report(
                success=success,
                reason=safe_reason,
                goal=fallback_goal,
                steps_taken=logs,
                recovery_events=rec_logs,
                last_failure=last_fail,
            )
        )
        if not success and state is not None and state.last_transport_detail:
            detail_clean = state.last_transport_detail.strip()[:200]
            if detail_clean and detail_clean not in final_report.explanation:
                from dataclasses import replace as _dc_replace

                final_report = _dc_replace(
                    final_report,
                    explanation=f"{final_report.explanation} ({detail_clean})",
                )
        exec_plan = None
        if state is not None and state.active_task_plan is not None:
            plan_steps = tuple(
                PlanStep(
                    step_id=st.subtask_id,
                    action="place",
                    target_object=st.target_object,
                    destination=st.destination,
                    rationale="subtask",
                )
                for st in state.active_task_plan.subtasks
            )
            exec_plan = sanitize_plan(
                ExecutionPlan(
                    version=state.task_plan_version,
                    goal_summary=instruction,
                    steps=plan_steps,
                    status="completed" if success else "aborted",
                    note=safe_reason,
                )
            )
        final_event = {
            **_base_event("final", steps_exec),
            "success": success,
            "reason": safe_reason,
            "steps_executed": steps_exec,
            "pick_attempts": total_picks,
            "obs_seq": obs_seq_val,
            "role_calls_used": state.role_calls_used if state is not None else 0,
            "task_plan_version": state.task_plan_version if state is not None else 0,
            "tool_plan_version": state.tool_plan_version if state is not None else 0,
            "plan": exec_plan.to_dict() if exec_plan else None,
            "verify": ver_val,
            "observation": compact_observation(obs_val),
            "final_report": final_report.to_dict(),
            "elapsed_ms": round((time.monotonic() - start_monotonic) * 1000.0, 2),
        }
        _emit(final_event)
        trace_str: str | None = None
        if trace_path is not None:
            path_obj = Path(trace_path)
            write_trace(path_obj, events)
            trace_str = str(path_obj)
        return RunResult(
            run_id=run_id,
            success=success,
            reason=safe_reason,
            seed=seed,
            scenario=scenario_name,
            backend_sha=safe_backend_sha,
            planner_mode=decider_mode,
            steps_executed=steps_exec,
            pick_attempts=total_picks,
            final_verify=ver_val,
            final_observation=compact_observation(obs_val),
            trace_path=trace_str,
            fault_source=safe_fault_source,
            events=tuple(events),
            plan=exec_plan,
            final_report=final_report,
        )

    # Track per-HTTP attempt debits cleanly even when decider runs internal format repairs.
    hook_debits_in_call = 0

    def _on_before_http_request(_role: RoleName, _model: str) -> None:
        nonlocal hook_debits_in_call
        if state is not None:
            state.role_calls_used += 1
        hook_debits_in_call += 1

    if isinstance(decider, VLMRoleClient):
        decider._before_request = _on_before_http_request

    def _call_role(
        role: RoleName,
        payload: dict[str, Any],
        *,
        subtask_id: str | None = None,
        goal_key: tuple[str, str] | None = None,
    ) -> tuple[RoleResult | None, str | None]:
        nonlocal hook_debits_in_call
        assert state is not None
        if _deadline_exceeded():
            return None, "timeout_exceeded"
        if state.role_calls_used >= limits.max_role_calls:
            return None, "role_call_budget_exhausted"

        remaining_calls = limits.max_role_calls - state.role_calls_used
        req = RoleRequest(
            role=role,
            payload=payload,
            remaining_timeout_s=_remaining_timeout(),
            remaining_role_calls=remaining_calls,
        )
        input_summary = {
            k: v
            for k, v in payload.items()
            if not isinstance(v, (bytes, bytearray))
        }
        _phase(f"role_{role}", state.actions_executed, role=role, obs_seq=state.obs_seq)
        hook_debits_in_call = 0
        try:
            res = decider.decide(role, req)
        except FrameUnavailableError:
            if hook_debits_in_call == 0 and isinstance(decider, VLMRoleClient):
                # Frame lookup failed before HTTP request.
                pass
            return None, "frame_unavailable"
        except PlannerTransportError as exc:
            if hook_debits_in_call == 0:
                state.role_calls_used += 1
            reason_code = "timeout_exceeded" if exc.code == "timeout_exceeded" else "vlm_transport_error"
            raw_detail = str(exc).strip()
            detail = raw_detail[:200] if raw_detail else reason_code
            state.last_transport_detail = detail
            model_name = (
                decider.routing.for_role(role).model
                if isinstance(decider, VLMRoleClient)
                else getattr(decider, "mode", "unknown")
            )
            _emit(
                {
                    **_base_event("role_decision", state.actions_executed),
                    "role": role,
                    "status": "failed",
                    "reason": reason_code,
                    "model": sanitize_code(model_name, "unknown"),
                    "subtask_id": subtask_id,
                    "canonical_goal_key": list(goal_key) if goal_key else None,
                    "task_plan_version": state.task_plan_version,
                    "tool_plan_version": state.tool_plan_version,
                    "obs_seq": state.obs_seq,
                    "attempts_made": max(1, hook_debits_in_call),
                    "format_repairs": 0,
                    "error_code": exc.code,
                    "error_detail": detail,
                    "input_summary": input_summary,
                    "output": None,
                }
            )
            return None, reason_code
        except RoleValidationError as exc:
            if hook_debits_in_call == 0 and exc.code != "ROLE_CALL_BUDGET_EXHAUSTED":
                state.role_calls_used += 1
            if exc.code == "ROLE_CALL_BUDGET_EXHAUSTED":
                return None, "role_call_budget_exhausted"
            diag_list = [dict(d) for d in exc.attempt_diagnostics]
            model_name = (
                decider.routing.for_role(role).model
                if isinstance(decider, VLMRoleClient)
                else getattr(decider, "mode", "unknown")
            )
            _emit(
                {
                    **_base_event("role_decision", state.actions_executed),
                    "role": role,
                    "status": "failed",
                    "reason": "invalid_role_output",
                    "model": sanitize_code(model_name, "unknown"),
                    "subtask_id": subtask_id,
                    "canonical_goal_key": list(goal_key) if goal_key else None,
                    "task_plan_version": state.task_plan_version,
                    "tool_plan_version": state.tool_plan_version,
                    "obs_seq": state.obs_seq,
                    "attempts_made": len(diag_list) if diag_list else max(1, hook_debits_in_call),
                    "format_repairs": max(0, len(diag_list) - 1),
                    "error_code": exc.error_code,
                    "schema_field": exc.schema_field,
                    "attempt_diagnostics": diag_list,
                    "input_summary": input_summary,
                    "output": None,
                }
            )
            return None, "invalid_role_output"
        except Exception:  # noqa: BLE001
            if hook_debits_in_call == 0:
                state.role_calls_used += 1
            return None, "invalid_role_output"

        if hook_debits_in_call == 0:
            state.role_calls_used += max(1, res.attempts_made)

        _emit(
            {
                **_base_event("role_decision", state.actions_executed),
                "role": role,
                "model": sanitize_code(res.model, "unknown"),
                "subtask_id": subtask_id,
                "canonical_goal_key": list(goal_key) if goal_key else None,
                "task_plan_version": state.task_plan_version,
                "tool_plan_version": state.tool_plan_version,
                "obs_seq": state.obs_seq,
                "latency_ms": res.latency_ms,
                "format_repairs": res.format_repairs,
                "attempts_made": res.attempts_made,
                "frame_attached": res.frame_attached,
                "frame_camera": res.frame_camera,
                "usage": res.usage,
                "attempt_diagnostics": [dict(d) for d in res.attempt_diagnostics],
                "input_summary": input_summary,
                "output": res.parsed.to_dict(),
            }
        )
        return res, None

    # 1. Tool discovery.
    _phase("tool_catalog", 0)
    try:
        catalog = ToolCatalog.from_plugin(plugin, allowed_motion_tools=("pick", "place", "release"))
    except Exception:  # noqa: BLE001
        _emit({**_base_event("error", 0), "error": {"code": "BACKEND_UNAVAILABLE", "retryable": False}})
        return _finish(False, "backend_unavailable")
    if not catalog.has_required_loop_tools():
        _emit({**_base_event("error", 0), "error": {"code": "MISSING_REQUIRED_TOOLS", "retryable": False}})
        return _finish(False, "backend_unavailable")
    allowed_tuple = catalog.sorted_motion_specs()
    _emit({**_base_event("tool_catalog", 0), "catalog": catalog.summary_for_trace()})

    # 2. Initial observe + deterministic mission grounding (expected ordered pairs).
    _phase("observing", 0)
    obs_res, obs_exc = safe_invoke(plugin, "observe", {})
    init_obs = extract_observation(obs_res) if (obs_res and obs_exc is None) else None
    if init_obs is None:
        _emit({**_base_event("initial_observe", 0), "status": "failed", "error": {"code": "BACKEND_UNAVAILABLE", "retryable": False}})
        return _finish(False, "backend_unavailable")

    mission_res = resolve_mission_from_observation(instruction, init_obs, scenario=scenario_name)
    if not mission_res.goals or mission_res.mission_predicate is None:
        reason = mission_res.reason or "ambiguous_goal"
        _emit({**_base_event("goal_check", 0), "status": "stopped", "reason": reason})
        return _finish(False, reason)

    state = WorkflowState(
        run_id=run_id,
        instruction=instruction,
        mission_goals=mission_res.goals,
        mission_predicate=mission_res.mission_predicate,
        current_obs=init_obs,
        obs_seq=1,
    )

    # 3. Role 1: Decompose user instruction into ordered TaskPlan + strict check against MissionSpec.
    r1_res, r1_err = _call_role(
        "decompose",
        {
            "instruction": instruction,
            "task_plan_version": 1,
            "obs_seq": state.obs_seq,
            "scene_state": state.current_obs,
            "capabilities": {"allowed_regions": ["left", "center", "right"], "max_subtasks": 2},
        },
    )
    if r1_err is not None or r1_res is None:
        return _finish(False, r1_err or "invalid_role_output")
    assert isinstance(r1_res.parsed, TaskPlan)
    state.task_plan_version = r1_res.parsed.task_plan_version
    state.active_task_plan = r1_res.parsed

    ok_plan, plan_err = _validate_task_plan_against_goals(
        list(state.mission_goals), r1_res.parsed, state.current_obs
    )
    if not ok_plan:
        _emit(
            {
                **_base_event("task_plan_rejected", 0),
                "obs_seq": state.obs_seq,
                "task_plan_version": state.task_plan_version,
                "reason": plan_err,
            }
        )
        return _finish(False, plan_err or "task_plan_mismatch")

    _emit(
        {
            **_base_event("task_plan_accepted", 0),
            "obs_seq": state.obs_seq,
            "task_plan_version": state.task_plan_version,
            "subtasks": [s.to_dict() for s in r1_res.parsed.subtasks],
        }
    )

    # 4. Initial verify over entire mission predicate.
    _phase("initial_verify", 0, obs_seq=state.obs_seq)
    init_ver, init_ver_exc = safe_invoke(plugin, "verify", {"predicate": state.mission_predicate})
    if init_ver_exc is not None or init_ver is None:
        return _finish(False, "backend_unavailable")
    mission_met, init_ver_summary = evaluate_verify(init_ver, state.current_obs)
    state.last_verify_summary = init_ver_summary
    _emit(
        {
            **_base_event("initial_check", 0),
            "obs_seq": state.obs_seq,
            "observation": compact_observation(state.current_obs),
            "verify": init_ver_summary,
        }
    )
    if not init_ver.success:
        return _finish(False, "verify_failed")
    if mission_met:
        return _finish(True, "goal_satisfied")

    def _run_inner_subtask(active_goal: Goal, subtask: SubtaskSpec) -> tuple[str, str]:
        """Execute one subtask inside the inner loop. Returns ('complete'|'escalate'|'stop', reason)."""
        assert state is not None
        gkey = _goal_key(active_goal)

        # Preliminary subtask verify before planning motion.
        pre_ver, pre_ver_exc = safe_invoke(plugin, "verify", {"predicate": active_goal.predicate})
        if pre_ver_exc is not None or pre_ver is None or not pre_ver.success:
            return "stop", "backend_unavailable" if (pre_ver_exc is not None or pre_ver is None) else "verify_failed"
        pre_met, pre_ver_summary = evaluate_verify(pre_ver, state.current_obs)
        state.last_verify_summary = pre_ver_summary
        if pre_met:
            sub_res, sub_err = _call_role(
                "subtask_verify",
                {
                    "active_subtask": subtask.to_dict(),
                    "obs_seq": state.obs_seq,
                    "scene_state": state.current_obs,
                    "verify_summary": pre_ver_summary,
                    "remaining_actions": max(0, limits.max_actions - state.actions_executed),
                },
                subtask_id=subtask.subtask_id,
                goal_key=gkey,
            )
            if sub_err:
                return "stop", sub_err
            assert isinstance(sub_res.parsed, SubtaskAssessment)  # type: ignore[union-attr]
            if gkey not in state.confirmed_keys:
                state.confirmed_keys.append(gkey)
            return "complete", "subtask_already_satisfied"

        tool_queue: list[PlannedToolStep] = []
        replan_reason: str | None = None

        while True:
            if _deadline_exceeded():
                return "stop", "timeout_exceeded"
            if state.actions_executed >= limits.max_actions:
                return "stop", "action_budget_exhausted"

            if not tool_queue:
                if state.tool_plan_version > 0 and replan_reason is not None:
                    used_replans = state.tool_replans_by_goal.get(gkey, 0)
                    if used_replans >= limits.max_tool_replans_per_subtask:
                        return "stop", "tool_replan_budget_exhausted"
                    state.tool_replans_by_goal[gkey] = used_replans + 1

                next_tp_ver = state.tool_plan_version + 1
                picks_used = state.pick_attempts_by_goal.get(gkey, 0)
                tp_res, tp_err = _call_role(
                    "tool_plan",
                    {
                        "active_subtask": subtask.to_dict(),
                        "obs_seq": state.obs_seq,
                        "tool_plan_version": next_tp_ver,
                        "scene_state": state.current_obs,
                        "allowed_tools": [spec.to_dict() for spec in allowed_tuple],
                        "replan_reason": replan_reason,
                        "budgets": {
                            "remaining_actions": limits.max_actions - state.actions_executed,
                            "remaining_pick_attempts": max(0, limits.max_pick_attempts_per_goal - picks_used),
                        },
                    },
                    subtask_id=subtask.subtask_id,
                    goal_key=gkey,
                )
                if tp_err is not None or tp_res is None:
                    return "stop", tp_err or "invalid_role_output"
                assert isinstance(tp_res.parsed, ToolPlan)
                tplan = tp_res.parsed
                state.tool_plan_version = next_tp_ver
                if tplan.status == "stop":
                    return "stop", sanitize_code(tplan.reason, "planner_stopped")
                if tplan.base_obs_seq != state.obs_seq or tplan.subtask_id != subtask.subtask_id:
                    return "stop", "stale_tool_plan"
                tool_queue = list(tplan.steps)
                replan_reason = None

            planned_step = tool_queue.pop(0)
            candidate = ToolCall(tool=planned_step.tool, arguments=planned_step.arguments)
            valid_call, _cand_code, cand_reason = validate_motion_candidate(
                candidate, active_goal, state.current_obs, catalog
            )
            if valid_call is None:
                return "stop", cand_reason or "invalid_arguments"

            step_num = state.actions_executed + 1
            picks_used = state.pick_attempts_by_goal.get(gkey, 0)
            pre_obs = state.current_obs
            pre_obs_seq = state.obs_seq
            outcome = execute_motion_step(
                plugin=plugin,
                catalog=catalog,
                goal=active_goal,
                validated_call=valid_call,
                current_obs=pre_obs,
                obs_seq=pre_obs_seq,
                step_num=step_num,
                remaining_actions=limits.max_actions - state.actions_executed,
                remaining_pick_attempts=max(0, limits.max_pick_attempts_per_goal - picks_used),
                deadline_exceeded=_deadline_exceeded,
                base_event=_base_event,
                emit_event=_emit,
                emit_phase=_phase,
                plan_version=state.tool_plan_version,
                extra_event_fields={
                    "subtask_id": subtask.subtask_id,
                    "canonical_goal_key": list(gkey),
                    "task_plan_version": state.task_plan_version,
                },
                exception_verify_predicate=state.mission_predicate,
                subtask_goal_satisfies_mission=False,
            )

            if outcome.action_invoked:
                state.actions_executed += 1
            if outcome.pick_invoked:
                state.pick_attempts_by_goal[gkey] = state.pick_attempts_by_goal.get(gkey, 0) + 1
            if outcome.step_log_entry:
                state.steps_taken_log.append(outcome.step_log_entry)
            if outcome.recovery_log_entry:
                state.recovery_log.append(outcome.recovery_log_entry)
            state.current_obs = outcome.current_obs
            state.obs_seq = outcome.output_obs_seq
            if outcome.verify_summary is not None:
                state.last_verify_summary = outcome.verify_summary
            if outcome.failure_analysis is not None:
                state.last_failure_analysis = outcome.failure_analysis
            elif outcome.plugin_success:
                state.last_failure_analysis = None

            # Clarification 4: Hard controller stops terminate immediately WITHOUT extra calls to Role 3 or 4.
            if outcome.terminal_reason is not None:
                return ("complete" if outcome.terminal_success else "stop"), outcome.terminal_reason

            # Compute deterministic post-condition match + check drift of earlier confirmed cubes.
            post_ok = outcome.plugin_success and _check_step_postcondition(planned_step, active_goal, state.current_obs)
            confirmed_goals_objs = [g for g in state.mission_goals if _goal_key(g) in state.confirmed_keys]
            drifted_confirmed = _find_unsatisfied_goals(confirmed_goals_objs, state.current_obs)

            # Role 3: Post-action step_verify (both pre/post snapshots + obs_seq + PNG attached per route config).
            sv_res, sv_err = _call_role(
                "step_verify",
                {
                    "active_subtask": subtask.to_dict(),
                    "input_obs_seq": pre_obs_seq,
                    "obs_seq": state.obs_seq,
                    "executed_call": valid_call.to_dict(),
                    "expected_postcondition": planned_step.expected_postcondition,
                    "plugin_result": {
                        "success": outcome.plugin_success,
                        "status": outcome.status,
                        "error": outcome.error_dict,
                    },
                    "state_before": pre_obs,
                    "state_after": state.current_obs,
                    "state_matches_expected": post_ok and not drifted_confirmed,
                    "verify_summary": outcome.verify_summary,
                },
                subtask_id=subtask.subtask_id,
                goal_key=gkey,
            )
            if sv_err is not None or sv_res is None:
                return "stop", sv_err or "invalid_role_output"
            assert isinstance(sv_res.parsed, StepAssessment)
            assessment = sv_res.parsed

            # Reconcile Role 3 evidence against environment reality (model never overrides plugin/observe).
            if not outcome.plugin_success:
                effective_step_status = "failed"
            elif not post_ok or drifted_confirmed:
                effective_step_status = "uncertain" if assessment.status == "passed" else assessment.status
            else:
                effective_step_status = assessment.status

            # Handle uncertain with bounded recheck.
            if effective_step_status == "uncertain":
                if drifted_confirmed:
                    return "escalate", "confirmed_subtask_drifted"
                if state.uncertain_rechecks_used >= limits.max_uncertain_rechecks:
                    return "stop", "uncertain_verification_stopped"
                state.uncertain_rechecks_used += 1
                re_obs, re_exc = safe_invoke(plugin, "observe", {})
                fresh = extract_observation(re_obs) if (re_obs and re_exc is None) else None
                if fresh is None:
                    return "stop", "backend_unavailable"
                state.current_obs = fresh
                state.obs_seq += 1
                post_ok = _check_step_postcondition(planned_step, active_goal, state.current_obs)
                re_sv, re_sv_err = _call_role(
                    "step_verify",
                    {
                        "active_subtask": subtask.to_dict(),
                        "input_obs_seq": pre_obs_seq,
                        "obs_seq": state.obs_seq,
                        "executed_call": valid_call.to_dict(),
                        "expected_postcondition": planned_step.expected_postcondition,
                        "plugin_result": {"success": outcome.plugin_success, "status": outcome.status, "error": outcome.error_dict},
                        "state_before": pre_obs,
                        "state_after": state.current_obs,
                        "state_matches_expected": post_ok,
                        "verify_summary": outcome.verify_summary,
                    },
                    subtask_id=subtask.subtask_id,
                    goal_key=gkey,
                )
                if re_sv_err is not None or re_sv is None:
                    return "stop", re_sv_err or "invalid_role_output"
                assert isinstance(re_sv.parsed, StepAssessment)
                if re_sv.parsed.status != "passed" or not post_ok:
                    return "stop", "uncertain_verification_stopped"
                effective_step_status = "passed"

            if effective_step_status == "failed":
                tool_queue.clear()  # Never execute stale tail after a failed step!
                picks_left = max(0, limits.max_pick_attempts_per_goal - state.pick_attempts_by_goal.get(gkey, 0))
                actions_left = max(0, limits.max_actions - state.actions_executed)
                err_code = (outcome.error_dict or {}).get("code", "ACTION_FAILED")
                retryable = bool((outcome.error_dict or {}).get("retryable", False))
                rec_res, rec_err = _call_role(
                    "recovery",
                    {
                        "active_subtask": subtask.to_dict(),
                        "obs_seq": state.obs_seq,
                        "error_code": err_code,
                        "retryable": retryable,
                        "failed_call": valid_call.to_dict(),
                        "step_assessment": assessment.to_dict(),
                        "state_after": state.current_obs,
                        "remaining_actions": actions_left,
                        "remaining_pick_attempts": picks_left,
                        "has_release": catalog.has_motion_tool("release"),
                    },
                    subtask_id=subtask.subtask_id,
                    goal_key=gkey,
                )
                if rec_err is not None or rec_res is None:
                    return "stop", rec_err or "invalid_role_output"
                assert isinstance(rec_res.parsed, RecoveryDecision)
                rec = rec_res.parsed
                if rec.action == "stop":
                    return "stop", sanitize_code(rec.reason_code, "recovery_stopped")
                if rec.action == "escalate":
                    return "escalate", sanitize_code(rec.reason_code, "subtask_escalated")

                # Safety gate: never retry `place` when gripper is empty (e.g. OBJECT_LOST); force replan_subtask (pick -> place).
                held_after = state.current_obs.get("held_object_id")
                if rec.action == "retry_step" and valid_call.tool == "place" and held_after is None:
                    replan_reason = f"forced_replan_after_{err_code}"
                else:
                    replan_reason = rec.reason_code
                continue

            # Nominal step passed cleanly.
            if drifted_confirmed:
                tool_queue.clear()
                return "escalate", "confirmed_subtask_drifted"

            # Check Role 6 (subtask_verify) if subtask verify succeeded OR tool queue is now empty.
            if outcome.goal_met or not tool_queue:
                sv6_res, sv6_err = _call_role(
                    "subtask_verify",
                    {
                        "active_subtask": subtask.to_dict(),
                        "obs_seq": state.obs_seq,
                        "scene_state": state.current_obs,
                        "verify_summary": outcome.verify_summary,
                        "remaining_actions": max(0, limits.max_actions - state.actions_executed),
                    },
                    subtask_id=subtask.subtask_id,
                    goal_key=gkey,
                )
                if sv6_err is not None or sv6_res is None:
                    return "stop", sv6_err or "invalid_role_output"
                assert isinstance(sv6_res.parsed, SubtaskAssessment)
                sub_assess = sv6_res.parsed

                # Controller gate: never accept complete unless independent verify satisfied!
                if outcome.goal_met and sub_assess.decision == "complete":
                    if gkey not in state.confirmed_keys:
                        state.confirmed_keys.append(gkey)
                    return "complete", "subtask_verified"
                if outcome.goal_met:
                    # Subtask is verified complete even if model hesitated.
                    if gkey not in state.confirmed_keys:
                        state.confirmed_keys.append(gkey)
                    return "complete", "subtask_verified"
                if sub_assess.decision == "complete" and not outcome.goal_met:
                    return "stop", "false_success_blocked"
                if sub_assess.decision == "escalate":
                    return "escalate", sanitize_code(sub_assess.reason_code, "subtask_escalated")
                tool_queue.clear()
                replan_reason = sub_assess.reason_code

    # 5. Outer subtask queue loop + drift recovery + Role 5 mission verification.
    pending_goals = list(state.mission_goals)
    subtask_by_key = {_goal_key(g): st for g, st in zip(state.mission_goals, state.active_task_plan.subtasks)}

    while True:
        escalated_reason: str | None = None
        while pending_goals:
            goal = pending_goals[0]
            gkey = _goal_key(goal)
            subtask = subtask_by_key[gkey]
            status, reason = _run_inner_subtask(goal, subtask)
            if status == "stop":
                return _finish(False, reason, report_goal=goal)
            if status == "escalate":
                escalated_reason = reason
                break
            pending_goals.pop(0)

        # Fresh outer observe + full mission verify BEFORE Role 5 (never exempt completed subtasks!).
        _phase("outer_verify", state.actions_executed, obs_seq=state.obs_seq)
        out_obs_res, out_obs_exc = safe_invoke(plugin, "observe", {})
        fresh_outer_obs = extract_observation(out_obs_res) if (out_obs_res and out_obs_exc is None) else None
        if fresh_outer_obs is None:
            return _finish(False, "backend_unavailable")
        state.current_obs = fresh_outer_obs
        state.obs_seq += 1

        out_ver_res, out_ver_exc = safe_invoke(plugin, "verify", {"predicate": state.mission_predicate})
        if out_ver_exc is not None or out_ver_res is None:
            return _finish(False, "backend_unavailable")
        mission_goal_met, mission_ver_summary = evaluate_verify(out_ver_res, state.current_obs)
        state.last_verify_summary = mission_ver_summary
        if not out_ver_res.success:
            return _finish(False, "verify_failed")

        drifted_or_pending = _find_unsatisfied_goals(state.mission_goals, state.current_obs)
        confirmed_ids = [t for t, _ in state.confirmed_keys if all((g.target_object != t) for g in drifted_or_pending)]
        if drifted_or_pending and escalated_reason is None and len(drifted_or_pending) < len(state.mission_goals):
            _emit(
                {
                    **_base_event("mission_drift_detected", state.actions_executed),
                    "obs_seq": state.obs_seq,
                    "drifted_targets": [g.target_object for g in drifted_or_pending],
                }
            )

        mv_res, mv_err = _call_role(
            "mission_verify",
            {
                "instruction": state.instruction,
                "obs_seq": state.obs_seq,
                "confirmed_subtasks": confirmed_ids,
                "pending_subtasks": [g.target_object for g in drifted_or_pending],
                "final_scene_state": state.current_obs,
                "mission_verify_summary": mission_ver_summary,
                "remaining_actions": max(0, limits.max_actions - state.actions_executed),
                "remaining_task_replans": max(0, limits.max_task_replans - state.task_replans_used),
                "escalation_reason": escalated_reason,
            },
        )
        if mv_err is not None or mv_res is None:
            return _finish(False, mv_err or "invalid_role_output")
        assert isinstance(mv_res.parsed, MissionAssessment)
        m_assess = mv_res.parsed

        # Controller gate: never allow false completion when independent mission verify or object states fail.
        if mission_goal_met and not drifted_or_pending:
            return _finish(True, "goal_satisfied")
        if m_assess.decision == "complete":
            return _finish(False, "false_success_blocked")

        # Try bounded outer replanning ONLY if drifted_or_pending goals remain and monotonic budgets allow.
        if m_assess.decision == "replan_task" and drifted_or_pending:
            if state.task_replans_used >= limits.max_task_replans:
                return _finish(False, "task_replan_budget_exhausted")
            if state.actions_executed >= limits.max_actions:
                return _finish(False, "action_budget_exhausted")
            first_key = _goal_key(drifted_or_pending[0])
            if state.pick_attempts_by_goal.get(first_key, 0) >= limits.max_pick_attempts_per_goal:
                return _finish(False, "pick_budget_exhausted")

            state.task_replans_used += 1
            next_tp_ver = state.task_plan_version + 1
            re_instr = "; ".join(g.instruction for g in drifted_or_pending)
            r1_re, r1_re_err = _call_role(
                "decompose",
                {
                    "instruction": re_instr,
                    "task_plan_version": next_tp_ver,
                    "obs_seq": state.obs_seq,
                    "scene_state": state.current_obs,
                    "capabilities": {"allowed_regions": ["left", "center", "right"], "max_subtasks": 2},
                },
            )
            if r1_re_err is not None or r1_re is None:
                return _finish(False, r1_re_err or "invalid_role_output")
            assert isinstance(r1_re.parsed, TaskPlan)
            state.task_plan_version = r1_re.parsed.task_plan_version
            state.active_task_plan = r1_re.parsed
            ok_replan, replan_err = _validate_task_plan_against_goals(
                drifted_or_pending, r1_re.parsed, state.current_obs
            )
            if not ok_replan:
                return _finish(False, replan_err or "task_plan_mismatch")

            pending_goals = list(drifted_or_pending)
            for g, st in zip(drifted_or_pending, r1_re.parsed.subtasks):
                subtask_by_key[_goal_key(g)] = st
            state.confirmed_keys = [k for k in state.confirmed_keys if k not in {_goal_key(g) for g in drifted_or_pending}]
            continue

        return _finish(False, sanitize_code(m_assess.reason_code, "mission_unsatisfied"))
