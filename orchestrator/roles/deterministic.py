"""Deterministic offline implementation of all six orchestrator roles for tests & baseline."""
from __future__ import annotations

import re
import time
from typing import Any

from ..contracts import ErrorInfo, ToolCall
from ..failure_analysis import analyze_failure
from ..goal_resolver import (
    _COLOR_PATTERNS,
    _NEGATION_PATTERNS,
    _UNSUPPORTED_PATTERNS,
    build_transfer_goal,
    resolve_goal_from_observation,
)
from ..tool_catalog import ToolCatalog
from .contracts import (
    MissionAssessment,
    PlannedToolStep,
    RecoveryDecision,
    RoleName,
    RoleRequest,
    RoleResult,
    StepAssessment,
    SubtaskAssessment,
    SubtaskSpec,
    TaskPlan,
    ToolPlan,
)

_CLAUSE_SPLIT_RE = re.compile(
    r"(?:\band\s+then\b|\bthen\b|\bafter\s+that\b|(?<!\w)потом(?!\w)|(?<!\w)затем(?!\w)|,|\band\b|(?<!\w)и(?!\w)|;)",
    flags=re.IGNORECASE,
)


def _decompose_ordered_subtasks(instruction: str, observation: dict[str, Any], version: int) -> TaskPlan:
    raw = instruction.strip()
    if not raw:
        return TaskPlan(status="rejected", task_plan_version=version, subtasks=(), reason="ambiguous_goal")

    text = re.sub(r"\s+", " ", raw.lower().replace("’", "'"))
    for neg in _NEGATION_PATTERNS:
        if re.search(neg, text):
            return TaskPlan(status="rejected", task_plan_version=version, subtasks=(), reason="unsupported_goal")
    for pat in _UNSUPPORTED_PATTERNS:
        if re.search(pat, text):
            return TaskPlan(status="rejected", task_plan_version=version, subtasks=(), reason="unsupported_goal")

    # First check if there are multiple sequential clauses (e.g. "first red to left, then blue to right").
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(raw) if c and c.strip()]
    resolved_clauses: list[tuple[str, str, str]] = []  # (clause_text, target_id, region)

    if len(clauses) > 1:
        matched_colors_total = {
            c for c, pats in _COLOR_PATTERNS.items() if any(re.search(p, text) for p in pats)
        }
        matched_ids_total = re.findall(r"\b[a-z]+_cube_\d+\b", text)
        if len(matched_colors_total) > 1 or len(dict.fromkeys(matched_ids_total)) > 1:
            for clause in clauses:
                res = resolve_goal_from_observation(clause, observation)
                if res.goal is not None and res.goal.target_object and res.goal.destination:
                    region = str(res.goal.destination.get("region", ""))
                    resolved_clauses.append((clause, res.goal.target_object, region))
            if len(resolved_clauses) == len(clauses) and 1 <= len(resolved_clauses) <= 2:
                seen_targets = {tid for _, tid, _ in resolved_clauses}
                if len(seen_targets) != len(resolved_clauses):
                    return TaskPlan(
                        status="rejected",
                        task_plan_version=version,
                        subtasks=(),
                        reason="unsupported_goal",
                    )
                subtasks = tuple(
                    SubtaskSpec(
                        subtask_id=f"s{idx + 1}",
                        instruction=clause_txt,
                        target_object=tid,
                        destination={"kind": "region", "region": reg},
                    )
                    for idx, (clause_txt, tid, reg) in enumerate(resolved_clauses)
                )
                return TaskPlan(
                    status="ok",
                    task_plan_version=version,
                    subtasks=subtasks,
                    reason="ordered_multi_transfer",
                )
            return TaskPlan(status="rejected", task_plan_version=version, subtasks=(), reason="ambiguous_goal")

    single = resolve_goal_from_observation(raw, observation)
    if single.goal is None or not single.goal.target_object or not single.goal.destination:
        return TaskPlan(
            status="rejected",
            task_plan_version=version,
            subtasks=(),
            reason=single.reason or "ambiguous_goal",
        )
    subtask = SubtaskSpec(
        subtask_id="s1",
        instruction=raw,
        target_object=single.goal.target_object,
        destination={"kind": "region", "region": str(single.goal.destination["region"])},
    )
    return TaskPlan(
        status="ok",
        task_plan_version=version,
        subtasks=(subtask,),
        reason="single_transfer",
    )


def _deterministic_tool_plan(payload: dict[str, Any]) -> ToolPlan:
    subtask = payload["active_subtask"]
    subtask_id = str(subtask["subtask_id"])
    target = str(subtask["target_object"])
    dest = dict(subtask["destination"])
    obs = dict(payload["scene_state"])
    obs_seq = int(payload.get("obs_seq", 1))
    version = int(payload.get("tool_plan_version", 1))
    allowed_specs = payload.get("allowed_tools", ())

    # Support both ToolSpec dicts and plain allowed tool names.
    tool_names: set[str] = set()
    for item in allowed_specs:
        if isinstance(item, dict) and isinstance(item.get("name"), str):
            tool_names.add(item["name"])
        elif hasattr(item, "name"):
            tool_names.add(str(item.name))
        elif isinstance(item, str):
            tool_names.add(item)

    held_id = obs.get("held_object_id")
    steps: list[PlannedToolStep] = []
    if held_id is not None and held_id != target:
        if "release" not in tool_names:
            return ToolPlan(
                status="stop",
                subtask_id=subtask_id,
                tool_plan_version=version,
                base_obs_seq=obs_seq,
                steps=(),
                reason="gripper_occupied_other_object",
            )
        steps.append(PlannedToolStep(tool="release", arguments={}, expected_postcondition="gripper_released"))
        steps.append(PlannedToolStep(tool="pick", arguments={"target": target}, expected_postcondition="holding_target"))
        steps.append(PlannedToolStep(tool="place", arguments={"destination": dest}, expected_postcondition="object_in_region_released"))
    elif held_id == target:
        steps.append(PlannedToolStep(tool="place", arguments={"destination": dest}, expected_postcondition="object_in_region_released"))
    else:
        steps.append(PlannedToolStep(tool="pick", arguments={"target": target}, expected_postcondition="holding_target"))
        steps.append(PlannedToolStep(tool="place", arguments={"destination": dest}, expected_postcondition="object_in_region_released"))

    return ToolPlan(
        status="ok",
        subtask_id=subtask_id,
        tool_plan_version=version,
        base_obs_seq=obs_seq,
        steps=tuple(steps[:3]),
        reason="deterministic_nominal_plan",
    )


def _deterministic_step_verify(payload: dict[str, Any]) -> StepAssessment:
    plugin_result = payload.get("plugin_result") or {}
    success = bool(plugin_result.get("success", False))
    state_matches = bool(payload.get("state_matches_expected", success))
    call = payload.get("executed_call") or {}
    tool_name = str(call.get("tool", "step"))
    if not success:
        err_code = str((plugin_result.get("error") or {}).get("code", "action_failed")).lower()
        return StepAssessment(
            status="failed",
            reason_code=err_code if re.fullmatch(r"[a-z][a-z0-9_]{1,63}", err_code) else "action_failed",
            evidence=(f"plugin_failed:{tool_name}",),
            state_matches_expected=False,
        )
    if not state_matches:
        return StepAssessment(
            status="uncertain",
            reason_code="postcondition_mismatch",
            evidence=(f"postcondition_mismatch:{tool_name}",),
            state_matches_expected=False,
        )
    return StepAssessment(
        status="passed",
        reason_code="step_confirmed",
        evidence=(f"telemetry_confirmed:{tool_name}",),
        state_matches_expected=True,
    )


def _deterministic_recovery(payload: dict[str, Any]) -> RecoveryDecision:
    error_code = str(payload.get("error_code", "UNKNOWN_ERROR"))
    retryable = bool(payload.get("retryable", False))
    failed_call = payload.get("failed_call") or {}
    tool_name = str(failed_call.get("tool", "pick"))
    subtask = payload.get("active_subtask") or {}
    target = str(subtask.get("target_object", ""))
    dest = dict(subtask.get("destination") or {"kind": "region", "region": "left"})
    state_after = dict(payload.get("state_after") or {})
    remaining_actions = int(payload.get("remaining_actions", 0))
    remaining_picks = int(payload.get("remaining_pick_attempts", 0))
    has_release = bool(payload.get("has_release", True))

    goal = build_transfer_goal(str(subtask.get("instruction", "recover")), target or "cube", str(dest.get("region", "left")))
    allowed_names = ["observe", "verify", "pick", "place"] + (["release"] if has_release else [])
    from plugins.mock import default_oracle_tool_specs

    specs = [s for s in default_oracle_tool_specs(include_release=has_release) if s.name in set(allowed_names)]
    catalog = ToolCatalog.from_specs(specs)

    diag = analyze_failure(
        ErrorInfo(code=error_code, message=error_code, retryable=retryable),
        ToolCall(tool=tool_name, arguments=dict(failed_call.get("arguments") or {})),
        state_after,
        goal=goal,
        catalog=catalog,
        remaining_actions=remaining_actions,
        remaining_pick_attempts=remaining_picks,
    )
    if diag.category == "fatal":
        return RecoveryDecision(action="stop", reason_code=diag.recommended_action.lower(), suggested_tool_hint=None)
    if diag.category == "needs_clear_gripper":
        return RecoveryDecision(action="replan_subtask", reason_code="clear_foreign_object", suggested_tool_hint="release")
    if error_code == "GRASP_FAILED" and diag.recommended_action == "re_observe_and_retry_pick":
        return RecoveryDecision(action="retry_step", reason_code="retry_pick_after_grasp_failed", suggested_tool_hint="pick")
    return RecoveryDecision(action="replan_subtask", reason_code=diag.recommended_action.lower(), suggested_tool_hint="pick")


def _deterministic_subtask_verify(payload: dict[str, Any]) -> SubtaskAssessment:
    ver = payload.get("verify_summary") or {}
    if bool(ver.get("goal_satisfied", False)):
        return SubtaskAssessment(decision="complete", reason_code="subtask_verified", unmet_condition=None)
    remaining = int(payload.get("remaining_actions", 0))
    if remaining <= 0:
        return SubtaskAssessment(
            decision="escalate",
            reason_code="subtask_budget_exhausted",
            unmet_condition="action budget exhausted before verify satisfied",
        )
    return SubtaskAssessment(
        decision="continue",
        reason_code="subtask_incomplete",
        unmet_condition=str(ver.get("status") or "unsatisfied"),
    )


def _deterministic_mission_verify(payload: dict[str, Any]) -> MissionAssessment:
    ver = payload.get("mission_verify_summary") or {}
    pending = payload.get("pending_subtasks") or []
    if bool(ver.get("goal_satisfied", False)) and not pending:
        return MissionAssessment(
            decision="complete",
            reason_code="mission_verified",
            summary="All expected subtasks verified and gripper released.",
        )
    replan_budget = int(payload.get("remaining_task_replans", 0))
    if replan_budget > 0 and int(payload.get("remaining_actions", 0)) >= 2:
        return MissionAssessment(
            decision="replan_task",
            reason_code="mission_incomplete",
            summary="Mission predicate is not yet satisfied; task replanning within budget.",
        )
    return MissionAssessment(
        decision="stop",
        reason_code="mission_unsatisfied",
        summary="Independent mission verification did not confirm full goal completion.",
    )


class DeterministicRoleDecider:
    """Offline rule-based RoleDecider exercising identical RoleRequest -> RoleResult contracts."""

    mode: str = "deterministic_roles"

    def decide(self, role: RoleName, context: RoleRequest) -> RoleResult:
        if context.role != role:
            raise ValueError(f"Role mismatch: decide({role!r}) received context for {context.role!r}")
        t0 = time.monotonic()
        payload = context.payload
        if role == "decompose":
            parsed = _decompose_ordered_subtasks(
                str(payload.get("instruction", "")),
                dict(payload.get("scene_state") or payload.get("observation") or {}),
                int(payload.get("task_plan_version", 1)),
            )
        elif role == "tool_plan":
            parsed = _deterministic_tool_plan(payload)
        elif role == "step_verify":
            parsed = _deterministic_step_verify(payload)
        elif role == "recovery":
            parsed = _deterministic_recovery(payload)
        elif role == "mission_verify":
            parsed = _deterministic_mission_verify(payload)
        elif role == "subtask_verify":
            parsed = _deterministic_subtask_verify(payload)
        else:  # pragma: no cover
            raise ValueError(f"Unsupported role: {role!r}")

        elapsed = (time.monotonic() - t0) * 1000.0
        return RoleResult(
            role=role,
            model="deterministic_roles",
            parsed=parsed,
            latency_ms=round(elapsed, 3),
            usage=None,
            format_repairs=0,
            raw_valid=True,
            frame_attached=False,
            frame_camera=None,
        )
