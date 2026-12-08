"""Deterministic baseline planner operating on the same StepContext as VLM planners."""
from __future__ import annotations

from ..contracts import Decision, StepContext
from ..failure_analysis import extract_goal_target_and_destination


class DeterministicPlanner:
    """Rule-based planner following active ExecutionPlan & fresh observation."""

    mode: str = "deterministic"

    def choose(self, context: StepContext) -> Decision:
        target, destination = extract_goal_target_and_destination(context.goal)
        if not target or not destination:
            return Decision.stop("ambiguous_goal")

        obs = context.observation
        objects = obs.get("objects", ())
        object_ids = {obj.get("id") for obj in objects if isinstance(obj, dict)}
        if target not in object_ids:
            return Decision.stop("target_not_found")

        gripper = obs.get("gripper")
        held_id = obs.get("held_object_id")
        allowed_names = {spec.name for spec in context.allowed_tools}

        # Never blindly retry pick when the gripper already holds something.
        if held_id is not None:
            if held_id == target:
                return Decision.tool_call("place", {"destination": destination})
            if "release" in allowed_names:
                return Decision.tool_call("release", {})
            return Decision.stop("gripper_occupied_other_object")

        if gripper == "holding":
            return Decision.stop("inconsistent_gripper_state")

        # Gripper is free -> pick target if pick budget allows.
        if context.remaining_pick_attempts <= 0:
            return Decision.stop("pick_budget_exhausted")

        return Decision.tool_call("pick", {"target": target})
