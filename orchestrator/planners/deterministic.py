"""Deterministic baseline planner operating on the same StepContext as future VLM planners."""
from __future__ import annotations

from typing import Any

from ..contracts import Decision, StepContext


def _extract_target_and_destination(context: StepContext) -> tuple[str | None, dict[str, Any] | None]:
    target = context.goal.target_object
    destination = context.goal.destination
    if target and destination:
        return target, destination

    # Fallback: extract single in_region leaf from predicate.all
    pred = context.goal.predicate
    leaves = pred.get("all", [pred]) if isinstance(pred, dict) else []
    for leaf in leaves:
        if isinstance(leaf, dict) and leaf.get("predicate") == "in_region":
            target = target or leaf.get("object")
            region = leaf.get("region")
            if destination is None and isinstance(region, str) and region:
                destination = {"kind": "region", "region": region}
    return target, destination


class DeterministicPlanner:
    """Rule-based planner: pick when gripper is empty, place when holding target, stop on conflict."""

    mode: str = "deterministic"

    def choose(self, context: StepContext) -> Decision:
        target, destination = _extract_target_and_destination(context)
        if not target or not destination:
            return Decision.stop("ambiguous_goal")

        obs = context.observation
        objects = obs.get("objects", ())
        object_ids = {obj.get("id") for obj in objects if isinstance(obj, dict)}
        if target not in object_ids:
            return Decision.stop("target_not_found")

        gripper = obs.get("gripper")
        held_id = obs.get("held_object_id")

        if gripper == "unknown":
            return Decision.stop("unknown_gripper_state")

        # Never blindly retry pick when the gripper already holds something.
        if held_id is not None:
            if held_id == target:
                return Decision.tool_call("place", {"destination": destination})
            return Decision.stop("gripper_occupied_other_object")

        if gripper == "holding":
            return Decision.stop("inconsistent_gripper_state")

        # Gripper is free -> pick target if pick budget allows.
        if context.remaining_pick_attempts <= 0:
            return Decision.stop("pick_budget_exhausted")

        return Decision.tool_call("pick", {"target": target})
