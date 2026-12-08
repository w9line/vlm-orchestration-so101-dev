"""Live observation-grounded GoalResolver for natural-language single-cube transfer tasks."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .contracts import Goal

_COLOR_PATTERNS: dict[str, tuple[str, ...]] = {
    "red": (r"\bred\b", r"(?<!\w)красн(?:ый|ого|ому|ым|ом|ую|ая)?(?!\w)"),
    "green": (r"\bgreen\b", r"(?<!\w)зел[её]н(?:ый|ого|ому|ым|ом|ую|ая)?(?!\w)"),
    "blue": (r"\bblue\b", r"(?<!\w)син(?:ий|его|ему|им|ем|юю|яя)?(?!\w)"),
    "yellow": (r"\byellow\b", r"(?<!\w)ж[её]лт(?:ый|ого|ому|ым|ом|ую|ая)?(?!\w)"),
}

_REGION_PATTERNS: dict[str, tuple[str, ...]] = {
    "left": (r"\bleft\b", r"(?<!\w)влево(?!\w)", r"(?<!\w)слева(?!\w)", r"(?<!\w)налево(?!\w)", r"(?<!\w)лев(?:ую|ой|ая|ом|о)(?!\w)"),
    "right": (r"\bright\b", r"(?<!\w)вправо(?!\w)", r"(?<!\w)справа(?!\w)", r"(?<!\w)направо(?!\w)", r"(?<!\w)прав(?:ую|ой|ая|ом|о)(?!\w)"),
    "center": (r"\bcenter\b", r"\bcentre\b", r"\bmiddle\b", r"(?<!\w)в\s+центр(?!\w)", r"(?<!\w)центр(?:е|а)?(?!\w)", r"(?<!\w)середин(?:у|е|а)(?!\w)"),
}

_UNSUPPORTED_PATTERNS: tuple[str, ...] = (
    r"\bstack\b",
    r"\bpush\b",
    r"\bcontainer\b",
    r"\binside\b",
    r"\bleft_of\b",
    r"\bright_of\b",
    r"(?<!\w)контейнер\w*",
    r"друг\s+на\s+друга",
    r"(?<!\w)стопк\w*",
    r"(?<!\w)толкн\w*",
)

_NEGATION_PATTERNS: tuple[str, ...] = (
    r"\bdon'?t\b",
    r"\bdo\s+not\b",
    r"\bnever\b",
    r"\bavoid\b",
    r"\bstop\s+moving\b",
    r"(?<!\w)не\s+надо(?!\w)",
    r"(?<!\w)нельзя(?!\w)",
    r"(?<!\w)не\s+(?:трогай|двигай|переноси|бери|клад\w*|ставь|перемещай)",
)


@dataclass(frozen=True)
class GoalResolution:
    """Result of grounding an instruction against live WorldState objects."""

    goal: Goal | None
    reason: str | None
    explanation: str
    candidates: tuple[str, ...] = ()


def build_transfer_goal(instruction: str, object_id: str, region: str, scenario: str = "tabletop") -> Goal:
    """Create a verified single-cube transfer Goal matching OracleBackend predicates."""
    predicate = {
        "all": [
            {"predicate": "in_region", "object": object_id, "region": region},
            {"predicate": "gripper_empty"},
            {"predicate": "stable", "object": object_id},
        ]
    }
    return Goal(
        instruction=instruction,
        predicate=predicate,
        target_object=object_id,
        destination={"kind": "region", "region": region},
        scenario=scenario,
    )


def resolve_goal_from_observation(
    instruction: str,
    observation: dict[str, Any] | None,
    *,
    scenario: str = "tabletop",
) -> GoalResolution:
    """Ground a natural-language transfer instruction against live objects in `observation`."""
    raw = instruction.strip()
    if not raw:
        return GoalResolution(
            goal=None,
            reason="ambiguous_goal",
            explanation="Empty instruction: cannot determine target object or destination.",
        )

    text = re.sub(r"\s+", " ", raw.lower().replace("’", "'"))
    for neg in _NEGATION_PATTERNS:
        if re.search(neg, text):
            return GoalResolution(
                goal=None,
                reason="unsupported_goal",
                explanation=f"Negated instruction {raw!r} is rejected to prevent unintended motion.",
            )
    for pat in _UNSUPPORTED_PATTERNS:
        if re.search(pat, text):
            return GoalResolution(
                goal=None,
                reason="unsupported_goal",
                explanation=f"Instruction {raw!r} requests an operation outside single-cube region transfer.",
            )

    matched_regions = {
        region
        for region, patterns in _REGION_PATTERNS.items()
        if any(re.search(pat, text) for pat in patterns)
    }
    if len(matched_regions) != 1:
        return GoalResolution(
            goal=None,
            reason="ambiguous_goal",
            explanation=f"Could not uniquely resolve destination region from {raw!r} (matched={sorted(matched_regions)}).",
        )
    target_region = next(iter(matched_regions))

    objects = observation.get("objects", ()) if isinstance(observation, dict) else ()
    valid_objects = [obj for obj in objects if isinstance(obj, dict) and isinstance(obj.get("id"), str)]

    matched_colors = {
        color
        for color, patterns in _COLOR_PATTERNS.items()
        if any(re.search(pat, text) for pat in patterns)
    }

    # 1. Exact object ID mention in instruction takes precedence and matches against live scene.
    mentioned_ids = [
        obj["id"]
        for obj in valid_objects
        if re.search(rf"(?<!\w){re.escape(obj['id'].lower())}(?!\w)", text)
    ]
    explicit_id_tokens = re.findall(r"\b[a-z]+_cube_\d+\b", text)

    if explicit_id_tokens:
        unique_tokens = list(dict.fromkeys(explicit_id_tokens))
        if len(unique_tokens) > 1:
            return GoalResolution(
                goal=None,
                reason="ambiguous_goal",
                explanation=f"Multiple target object IDs mentioned: {unique_tokens}.",
                candidates=tuple(unique_tokens),
            )
        token = unique_tokens[0]
        live_match = [obj for obj in valid_objects if obj["id"].lower() == token]
        if not live_match:
            return GoalResolution(
                goal=None,
                reason="target_not_found",
                explanation=f"Requested object ID {token!r} is not present in the current observation.",
            )
        chosen = live_match[0]
        if chosen.get("kind") != "cube":
            return GoalResolution(
                goal=None,
                reason="unsupported_goal",
                explanation=f"Object {chosen['id']!r} has kind={chosen.get('kind')!r}; only cubes are supported.",
            )
        conflicting_colors = matched_colors - ({chosen.get("color")} if chosen.get("color") else set())
        if conflicting_colors:
            return GoalResolution(
                goal=None,
                reason="ambiguous_goal",
                explanation=f"Instruction mentions both {chosen['id']} and another color {sorted(conflicting_colors)}.",
                candidates=(chosen["id"],),
            )
        return GoalResolution(
            goal=build_transfer_goal(raw, chosen["id"], target_region, scenario=scenario),
            reason=None,
            explanation=f"Grounded explicit ID {chosen['id']} -> region {target_region}.",
            candidates=(chosen["id"],),
        )

    if len(mentioned_ids) > 1:
        return GoalResolution(
            goal=None,
            reason="ambiguous_goal",
            explanation=f"Multiple object IDs in instruction: {mentioned_ids}.",
            candidates=tuple(mentioned_ids),
        )
    if len(mentioned_ids) == 1:
        chosen_id = mentioned_ids[0]
        chosen_obj = next(obj for obj in valid_objects if obj["id"] == chosen_id)
        if chosen_obj.get("kind") != "cube":
            return GoalResolution(
                goal=None,
                reason="unsupported_goal",
                explanation=f"Object {chosen_id!r} has kind={chosen_obj.get('kind')!r}; only cubes are supported.",
            )
        conflicting_colors = matched_colors - ({chosen_obj.get("color")} if chosen_obj.get("color") else set())
        if conflicting_colors:
            return GoalResolution(
                goal=None,
                reason="ambiguous_goal",
                explanation=f"Instruction mentions both {chosen_id} and another color {sorted(conflicting_colors)}.",
                candidates=(chosen_id,),
            )
        return GoalResolution(
            goal=build_transfer_goal(raw, chosen_id, target_region, scenario=scenario),
            reason=None,
            explanation=f"Grounded object ID {chosen_id} -> region {target_region}.",
            candidates=(chosen_id,),
        )

    # 2. Color-based resolution against live scene objects (catches duplicates & missing colors!).
    if len(matched_colors) == 0:
        # Check for unknown color adjectives like purple/orange/white/black
        if re.search(r"\b(?:purple|orange|white|black|pink|brown)\b|фиолетов|оранжев|бел|черн|розов", text):
            return GoalResolution(
                goal=None,
                reason="target_not_found",
                explanation=f"Requested object color in {raw!r} does not match any known cube in the scene.",
            )
        return GoalResolution(
            goal=None,
            reason="ambiguous_goal",
            explanation=f"Instruction {raw!r} does not specify a target cube color or ID.",
        )

    if len(matched_colors) > 1:
        return GoalResolution(
            goal=None,
            reason="ambiguous_goal",
            explanation=f"Multiple colors matched in {raw!r}: {sorted(matched_colors)}.",
        )

    target_color = next(iter(matched_colors))
    candidates = tuple(
        obj["id"]
        for obj in valid_objects
        if obj.get("color") == target_color and obj.get("kind") == "cube"
    )

    if len(candidates) == 0:
        return GoalResolution(
            goal=None,
            reason="target_not_found",
            explanation=f"No {target_color} cube found in current observation.",
        )
    if len(candidates) > 1:
        return GoalResolution(
            goal=None,
            reason="ambiguous_goal",
            explanation=f"Multiple {target_color} cubes found in scene: {list(candidates)}. Specify exact ID.",
            candidates=candidates,
        )

    chosen_id = candidates[0]
    return GoalResolution(
        goal=build_transfer_goal(raw, chosen_id, target_region, scenario=scenario),
        reason=None,
        explanation=f"Grounded {target_color} cube to live ID {chosen_id} -> region {target_region}.",
        candidates=candidates,
    )
