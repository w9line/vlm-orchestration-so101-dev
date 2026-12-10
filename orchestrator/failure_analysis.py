"""Explicit planning, failure diagnosis, replanning, and structured final reporting."""
from __future__ import annotations

import re
from typing import Any

from .contracts import (
    ErrorInfo,
    ExecutionPlan,
    FailureAnalysis,
    FinalReport,
    Goal,
    PlanStep,
    ToolCall,
)
from .tool_catalog import ToolCatalog

_SAFE_CODE_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_SAFE_LOG_ITEM_RE = re.compile(r"^[A-Za-z0-9_.:()/>-]{1,96}$")


def _safe_token(value: Any, default: str = "UNSPECIFIED") -> str:
    if isinstance(value, str) and _SAFE_CODE_RE.fullmatch(value):
        return value
    return default


def _safe_log_item(value: Any, default: str = "step") -> str:
    if isinstance(value, str) and _SAFE_LOG_ITEM_RE.fullmatch(value):
        return value
    return default

# Codes that are physically recoverable by re-observing and replanning even if the backend
# omitted retryable=True (e.g. so101-oracle-backend@234b140 emits retryable=False on OBJECT_LOST).
_ALWAYS_RECOVERABLE_CODES: frozenset[str] = frozenset({"OBJECT_LOST"})
_RETRYABLE_RECOVERY_CODES: frozenset[str] = frozenset(
    {
        "GRASP_FAILED",
        "OBJECT_LOST",
        "PLACEMENT_FAILED",
        "UNSTABLE_PLACEMENT",
        "RELEASE_FAILED",
        "TARGET_UNREACHABLE",
    }
)


def extract_goal_target_and_destination(goal: Goal) -> tuple[str | None, dict[str, Any] | None]:
    """Extract exact target object ID and destination from a Goal."""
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


def build_plan(
    goal: Goal,
    observation: dict[str, Any],
    catalog: ToolCatalog,
    *,
    version: int = 1,
    status: str = "active",
    note: str = "",
) -> ExecutionPlan:
    """Construct or replan a step sequence from live observation and available motion tools."""
    target, destination = extract_goal_target_and_destination(goal)
    summary = f"Transfer {target or '?'} -> {destination.get('region') if isinstance(destination, dict) else '?'}"
    if not target or not destination:
        return ExecutionPlan(
            version=version,
            goal_summary=summary,
            steps=(),
            status="aborted",
            note="Goal target or destination is unspecified.",
        )

    objects = observation.get("objects", ())
    object_ids = {obj.get("id") for obj in objects if isinstance(obj, dict)}
    if target not in object_ids:
        return ExecutionPlan(
            version=version,
            goal_summary=summary,
            steps=(),
            status="aborted",
            note=f"Target {target} is absent from live observation.",
        )

    held_id = observation.get("held_object_id")
    steps: list[PlanStep] = []

    if held_id is not None:
        if held_id == target:
            steps.append(
                PlanStep(
                    step_id=f"v{version}-place",
                    action="place",
                    target_object=target,
                    destination=destination,
                    rationale="Target is already held; move to destination and release.",
                )
            )
        elif catalog.has_motion_tool("release"):
            steps.append(
                PlanStep(
                    step_id=f"v{version}-release",
                    action="release",
                    target_object=held_id,
                    rationale=f"Gripper holds foreign object {held_id}; release before picking {target}.",
                )
            )
            steps.append(
                PlanStep(
                    step_id=f"v{version}-pick",
                    action="pick",
                    target_object=target,
                    rationale=f"Pick target {target} after clearing gripper.",
                )
            )
            steps.append(
                PlanStep(
                    step_id=f"v{version}-place",
                    action="place",
                    target_object=target,
                    destination=destination,
                    rationale="Place target in destination region.",
                )
            )
        else:
            return ExecutionPlan(
                version=version,
                goal_summary=summary,
                steps=(),
                status="aborted",
                note=f"Gripper holds foreign object {held_id} and plugin exposes no release tool.",
            )
    else:
        steps.append(
            PlanStep(
                step_id=f"v{version}-pick",
                action="pick",
                target_object=target,
                rationale=f"Grasp target {target}.",
            )
        )
        steps.append(
            PlanStep(
                step_id=f"v{version}-place",
                action="place",
                target_object=target,
                destination=destination,
                rationale="Place target in destination region.",
            )
        )

    plan_status = "replanned" if status == "replanned" else "active"
    return ExecutionPlan(
        version=version,
        goal_summary=summary,
        steps=tuple(steps),
        status=plan_status,
        note=note,
    )


def analyze_failure(
    error: ErrorInfo | None,
    tool_call: ToolCall,
    observation_after: dict[str, Any],
    *,
    goal: Goal,
    catalog: ToolCatalog,
    remaining_actions: int,
    remaining_pick_attempts: int,
) -> FailureAnalysis:
    """Diagnose an action failure against fresh observation and remaining budgets."""
    code = _safe_token(error.code if error is not None else None, "UNKNOWN_ERROR")
    explicit_retryable = bool(error.retryable) if error is not None else False
    held_raw = observation_after.get("held_object_id")
    held_id = _safe_token(held_raw, "unknown_obj") if isinstance(held_raw, str) else None
    target_raw, _ = extract_goal_target_and_destination(goal)
    target = _safe_token(target_raw, "unknown_target") if isinstance(target_raw, str) else None

    if code == "GRASP_FAILED":
        if not explicit_retryable:
            return FailureAnalysis(
                error_code=code,
                category="fatal",
                retryable=False,
                recommended_action="stop_and_explain",
                explanation="GRASP_FAILED marked non-retryable by plugin; stopping safely.",
            )
        if held_id is not None and held_id != target:
            if catalog.has_motion_tool("release") and remaining_actions >= 3:
                return FailureAnalysis(
                    error_code=code,
                    category="needs_clear_gripper",
                    retryable=True,
                    recommended_action="release_then_replan",
                    explanation=f"Grasp failed and foreign object {held_id} is held; release and replan.",
                )
            return FailureAnalysis(
                error_code=code,
                category="fatal",
                retryable=False,
                recommended_action="stop_gripper_occupied",
                explanation=f"Grasp failed while holding {held_id} with no recovery path.",
            )
        if remaining_pick_attempts <= 0:
            return FailureAnalysis(
                error_code=code,
                category="fatal",
                retryable=False,
                recommended_action="stop_pick_budget_exhausted",
                explanation="GRASP_FAILED occurred with no remaining pick attempts.",
            )
        if remaining_actions < 2:
            return FailureAnalysis(
                error_code=code,
                category="fatal",
                retryable=False,
                recommended_action="stop_action_budget_exhausted",
                explanation="GRASP_FAILED occurred but remaining action budget (<2) cannot complete pick + place.",
            )
        return FailureAnalysis(
            error_code=code,
            category="recoverable",
            retryable=True,
            recommended_action="re_observe_and_retry_pick",
            explanation="GRASP_FAILED left gripper empty; re-observe scene and retry pick.",
        )

    if code == "OBJECT_LOST":
        if held_id is not None and held_id != target:
            if catalog.has_motion_tool("release") and remaining_actions >= 3:
                return FailureAnalysis(
                    error_code=code,
                    category="needs_clear_gripper",
                    retryable=True,
                    recommended_action="release_then_replan",
                    explanation=f"OBJECT_LOST left foreign object {held_id} held; release and replan.",
                )
            return FailureAnalysis(
                error_code=code,
                category="fatal",
                retryable=False,
                recommended_action="stop_gripper_occupied",
                explanation="OBJECT_LOST left gripper occupied with no release path.",
            )
        if held_id is None:
            if remaining_pick_attempts > 0 and remaining_actions >= 2:
                return FailureAnalysis(
                    error_code=code,
                    category="recoverable",
                    retryable=True,
                    recommended_action="replan_pick_then_place",
                    explanation="OBJECT_LOST during transfer; re-observed dropped object, replanning pick -> place.",
                )
            if remaining_pick_attempts <= 0:
                return FailureAnalysis(
                    error_code=code,
                    category="fatal",
                    retryable=False,
                    recommended_action="stop_pick_budget_exhausted",
                    explanation="OBJECT_LOST occurred with no remaining pick attempts to re-grasp.",
                )
            return FailureAnalysis(
                error_code=code,
                category="fatal",
                retryable=False,
                recommended_action="stop_budget_insufficient",
                explanation="OBJECT_LOST occurred but remaining action budget (<2) cannot complete pick + place.",
            )
        return FailureAnalysis(
            error_code=code,
            category="recoverable",
            retryable=True,
            recommended_action="replan_place",
            explanation="OBJECT_LOST reported while target remains held; retry place.",
        )

    if code == "GRIPPER_OCCUPIED":
        if held_id is not None and held_id != target and catalog.has_motion_tool("release") and remaining_actions >= 3:
            return FailureAnalysis(
                error_code=code,
                category="needs_clear_gripper",
                retryable=True,
                recommended_action="release_then_replan",
                explanation=f"Gripper occupied by {held_id}; insert release before picking {target}.",
            )
        return FailureAnalysis(
            error_code=code,
            category="fatal",
            retryable=False,
            recommended_action="stop_gripper_occupied",
            explanation="Gripper occupied without a valid release/recovery path.",
        )

    is_recoverable = (code in _ALWAYS_RECOVERABLE_CODES) or (
        explicit_retryable and code in _RETRYABLE_RECOVERY_CODES
    )
    if is_recoverable and remaining_actions >= 1:
        if tool_call.tool == "place" and held_id is None and remaining_pick_attempts <= 0:
            return FailureAnalysis(
                error_code=code,
                category="fatal",
                retryable=False,
                recommended_action="stop_pick_budget_exhausted",
                explanation=f"{code} left gripper empty with no pick budget left.",
            )
        return FailureAnalysis(
            error_code=code,
            category="recoverable",
            retryable=True,
            recommended_action="replan_from_fresh_observation",
            explanation=f"Recoverable {code} during {tool_call.tool}; replanning from fresh observation.",
        )

    return FailureAnalysis(
        error_code=code,
        category="fatal",
        retryable=False,
        recommended_action="stop_and_explain",
        explanation=f"Non-retryable failure {code} during {tool_call.tool}; aborting safely.",
    )


def build_final_report(
    *,
    success: bool,
    reason: str,
    goal: Goal,
    steps_taken: list[str],
    recovery_events: list[str],
    last_failure: FailureAnalysis | None = None,
) -> FinalReport:
    """Build structured user-facing report ('сообщить о результате' or 'объяснись')."""
    target_raw, dest = extract_goal_target_and_destination(goal)
    target = _safe_token(target_raw, "target") if isinstance(target_raw, str) else "target"
    region_raw = dest.get("region") if isinstance(dest, dict) else "?"
    region = _safe_token(region_raw, "unknown") if isinstance(region_raw, str) else "unknown"
    safe_reason = _safe_token(reason, "stopped")
    safe_steps = tuple(_safe_log_item(s, "step") for s in steps_taken)
    safe_recoveries = tuple(_safe_log_item(r, "recovery") for r in recovery_events)

    if success:
        headline = f"Goal satisfied: {target} placed in {region} and verified."
        if not safe_steps:
            explanation = "Initial verify confirmed the target was already in place with gripper released."
        elif safe_recoveries:
            explanation = (
                f"Completed in {len(safe_steps)} step(s) with recovery ({'; '.join(safe_recoveries)}). "
                "Independent verify confirmed placement, stability, and gripper release."
            )
        else:
            explanation = (
                f"Completed cleanly in {len(safe_steps)} step(s). "
                "Independent verify confirmed placement, stability, and gripper release."
            )
        return FinalReport(
            status="goal_satisfied",
            headline=headline,
            explanation=explanation,
            steps_taken=safe_steps,
            recovery_events=safe_recoveries,
            final_reason=safe_reason,
        )

    headline = f"Execution stopped ({safe_reason})."
    if last_failure is not None:
        explanation = f"Stopped with reason={safe_reason}: {last_failure.explanation}"
    else:
        explanation = f"Stopped with reason={safe_reason} after {len(safe_steps)} action(s)."
    return FinalReport(
        status="failed",
        headline=headline,
        explanation=explanation,
        steps_taken=safe_steps,
        recovery_events=safe_recoveries,
        final_reason=safe_reason,
    )
